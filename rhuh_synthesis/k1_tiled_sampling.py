"""EXP-2026-022 B1, "Lấy mẫu 3D" (card ``experiments/registry/EXP-2026-022.md``): 3D tiles over the generated band and
the tiled DDIM sampler of the 020 refiner. CPU-testable; nothing here reads files, loads K1 or names a patient.

- ``tile_origins``: tiles [16, 48, 48], stride [8, 24, 24], from the lower corner of bbox(F) on the frame. Per axis the
  origins rise by the stride while the tile stays wholly inside the bbox, and a last origin touching the bbox's upper
  bound is added when missing. An axis where the bbox is shorter than the tile gets one tile centred on the bbox
  (origin rounded down) and clamped into the frame and the generated box. A generated box (or frame) shorter than the
  tile on an axis blocks the case. Origins are deduplicated, sorted Z, Y, X, and only tiles that meet F are kept; every
  F voxel must be covered (else an error: never a silent hole).
- ``hann_window``: the product of three symmetric Hann windows (``numpy.hanning``) floored at 0.05 per axis, float32.
- ``merge_predictions``: per voxel, the window-weighted mean of the tiles' clean residual r0 and mask LOGITS (never
  probabilities or hard labels), float32 accumulators in the fixed tile order, divided by the voxel's weight sum;
  voxels no tile covers are reported (``covered`` False) and never divided by zero.
- ``tiled_refine_sample``: 020's sampler (``k1_joint_refine_model.refine_sample``) on the whole band. One shared noise
  tensor of the band per seed (cut per tile, no new draw inside a tile). At every timestep the 5-channel band state is
  locked outside F (020's ``lock_outside``), every tile runs from that same snapshot, r0 and logits are merged, the
  softmax follows the merge, one DDIM step (020's ``ddim_x0_step``) runs on the whole band, and voxels no tile covers
  take the lock of the next timestep. Labels are the argmax once, at the end. With exactly one tile the merge is
  bypassed: inside the tile the trajectory equals 020's sampler on the cut inputs bit for bit. The scaffold must be a
  one-hot of IDs 0 and 1 (no ID 2 or 3 can enter through the lock), and every state and prediction is checked finite
  at every step (nothing is clipped).
- ``seam_report``: at every tile interface plane inside the band, the mean absolute step normal to the plane over
  voxels with F on both sides, for the output and for the base B at the same coordinates, against the planes up to
  ``neighbours`` away; the worst plane is the largest (output excess over its neighbours) minus (B's excess over its
  neighbours). Descriptive: no threshold (the card fixes none).

Choices where the card is not explicit (literal reading, recorded here):
- "chặn vào frame và dải sinh": the generated box is the z band of ``k1_pre_scenario.z_band`` and, in plane, the
  bounding box of the frame voxels the K1 crop covers; tiles are clamped into frame ∩ box.
- The Hann window is the symmetric one (zeros at both ends before the floor), so a tile's border voxels weigh 0.05.
- Voxels no tile covers lie outside F (every F voxel is covered); they take the locked state, i.e. residual 0 and
  the scaffold one-hot noised to the next timestep, exactly as 020's lock outside F.

Tensors are [B, C, Z, Y, X] with B = 1; origins are band-relative (Z, Y, X) integers unless a function says frame.
"""
from __future__ import annotations

import numpy as np
import torch

from .joint_pixel3d import JOINT_CHANNELS, NUM_CLASSES
from .k1_joint_refine_model import ARMS, ddim_x0_step, lock_outside

TILE = (16, 48, 48)
STRIDE = (8, 24, 24)
HANN_FLOOR = 0.05


class TilingError(ValueError):
    """A case that cannot be tiled (``reason`` is a stable code: FRAME_SMALLER_THAN_TILE, BOX_SMALLER_THAN_TILE,
    EMPTY_F, F_OUTSIDE_BOX)."""

    def __init__(self, reason, message):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


def _triple(value, name):
    values = tuple(int(v) for v in value)
    if len(values) != 3 or min(values) < 1:
        raise ValueError(f"{name} must be three positive integers")
    return values


def axis_origins(lo, hi, *, tile, stride, limit_lo, limit_hi):
    """Tile origins on one axis for the bbox [lo, hi) (hi exclusive), inside the allowed range [limit_lo, limit_hi)."""
    lo, hi, tile, stride = int(lo), int(hi), int(tile), int(stride)
    limit_lo, limit_hi = int(limit_lo), int(limit_hi)
    if not (limit_lo <= lo < hi <= limit_hi):
        raise TilingError("F_OUTSIDE_BOX", "the bbox of F must lie inside the allowed range")
    if limit_hi - limit_lo < tile:
        raise TilingError("BOX_SMALLER_THAN_TILE", f"allowed range {limit_hi - limit_lo} < tile {tile}")
    if stride < 1:
        raise ValueError("stride must be positive")
    if hi - lo >= tile:
        origins = list(range(lo, hi - tile + 1, stride))
        if origins[-1] + tile < hi:
            origins.append(hi - tile)
        return origins
    origin = lo + (hi - lo - tile) // 2  # centred on the bbox, rounded down (floor)
    return [min(max(origin, limit_lo), limit_hi - tile)]


def tile_slices(origin, tile):
    """The (Z, Y, X) slices of a tile."""
    return tuple(slice(int(o), int(o) + int(n)) for o, n in zip(origin, tile))


def tile_origins(edit, box, *, tile=TILE, stride=STRIDE):
    """``(origins [N, 3] int64 frame coordinates, record)`` of the tiles over F (``edit``, the whole frame).

    ``box`` is ((z0, z1), (y0, y1), (x0, x1)): the generated box on the frame (half open). F must lie inside it."""
    edit = np.asarray(edit, bool)
    if edit.ndim != 3:
        raise ValueError("F must be a [Z, Y, X] frame volume")
    tile, stride = _triple(tile, "tile"), _triple(stride, "stride")
    for size, n in zip(edit.shape, tile):
        if size < n:
            raise TilingError("FRAME_SMALLER_THAN_TILE", f"frame {edit.shape} is smaller than the tile {tile}")
    if not edit.any():
        raise TilingError("EMPTY_F", "F is empty")
    box = [(max(0, int(a)), min(n, int(b))) for (a, b), n in zip(box, edit.shape)]
    points = np.argwhere(edit)
    lo, hi = points.min(axis=0), points.max(axis=0) + 1
    per_axis = [axis_origins(lo[a], hi[a], tile=tile[a], stride=stride[a], limit_lo=box[a][0], limit_hi=box[a][1])
                for a in range(3)]
    grid = sorted({(z, y, x) for z in per_axis[0] for y in per_axis[1] for x in per_axis[2]})
    kept, covered = [], np.zeros(edit.shape, bool)
    for origin in grid:
        sl = tile_slices(origin, tile)
        if edit[sl].any():
            kept.append(origin)
            covered[sl] = True
    holes = int((edit & ~covered).sum())
    if holes:
        raise AssertionError(f"{holes} F voxels are covered by no tile: a code error")
    origins = np.asarray(kept, np.int64).reshape(-1, 3)
    record = {"tile": list(tile), "stride": list(stride), "box": [list(b) for b in box],
              "f_bbox": [[int(a), int(b)] for a, b in zip(lo, hi)],
              "per_axis_origins": [[int(v) for v in values] for values in per_axis],
              "grid_tiles": len(grid), "tiles": len(kept), "dropped_tiles_without_F": len(grid) - len(kept),
              "f_voxels": int(edit.sum()), "f_voxels_uncovered": holes}
    return origins, record


def hann_window(tile, floor=HANN_FLOOR):
    """float32 [tz, ty, tx]: the product of three symmetric Hann windows, each floored at ``floor``."""
    tile = _triple(tile, "tile")
    axes = [np.maximum(np.hanning(n), float(floor)) for n in tile]  # np.hanning(1) == [1.0]
    return (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).astype(np.float32)


def merge_predictions(predictions, origins, tile, band_shape, *, window=None, device=None):
    """``(r0 [1, 1, *band], logits [1, 4, *band], covered [1, *band] bool, weight [1, 1, *band])``.

    ``predictions`` holds (r0 [1, 1, *tile], logits [1, 4, *tile]) in the order of ``origins`` (band-relative); the
    merge is the window-weighted mean per voxel in float32, in that order. Uncovered voxels hold 0 and covered False."""
    tile = _triple(tile, "tile")
    band_shape = _triple(band_shape, "band_shape")
    if len(predictions) != len(origins) or not len(origins):
        raise ValueError("One prediction per tile is needed, and at least one tile")
    w = torch.as_tensor(hann_window(tile) if window is None else np.asarray(window, np.float32), device=device)
    if tuple(w.shape) != tile:
        raise ValueError("The window must have the tile shape")
    w = w[None, None]
    acc_r = torch.zeros((1, 1, *band_shape), dtype=torch.float32, device=device)
    acc_l = torch.zeros((1, NUM_CLASSES, *band_shape), dtype=torch.float32, device=device)
    weight = torch.zeros((1, 1, *band_shape), dtype=torch.float32, device=device)
    for (r0, logits), origin in zip(predictions, origins):
        if tuple(r0.shape) != (1, 1, *tile) or tuple(logits.shape) != (1, NUM_CLASSES, *tile):
            raise ValueError("A tile prediction does not have the tile shape (or the class axis is not axis 1)")
        sl = (slice(None), slice(None), *tile_slices(origin, tile))
        if any(s.stop > n or s.start < 0 for s, n in zip(sl[2:], band_shape)):
            raise ValueError("A tile leaves the band")
        acc_r[sl] += r0.to(acc_r) * w
        acc_l[sl] += logits.to(acc_l) * w
        weight[sl] += w
    covered = weight > 0
    safe = torch.where(covered, weight, torch.ones_like(weight))
    r0 = torch.where(covered, acc_r / safe, torch.zeros_like(acc_r))
    logits = torch.where(covered, acc_l / safe, torch.zeros_like(acc_l))
    return r0, logits, covered[:, 0], weight


def _finite(name, tensor, step):
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(f"Non-finite {name} at sampling step {step}")


def coverage_of(origins, tile, band_shape, device=None):
    """[1, *band] bool: voxels covered by at least one tile."""
    covered = torch.zeros((1, *band_shape), dtype=torch.bool, device=device)
    for origin in origins:
        covered[(slice(None), *tile_slices(origin, tile))] = True
    return covered


@torch.no_grad()
def tiled_refine_sample(model, condition, presence, edit, scaffold, *, alphas, steps, initial_noise, arm, origins,
                        tile=TILE):
    """``{"residual", "mask_probs", "labels", "covered", "steps_checked", "tiles"}`` on the whole band.

    ``condition`` [1, 4, *band], ``edit`` [1, *band] bool (F), ``scaffold`` [1, 4, *band] one-hot (the lock's clean
    mask), ``initial_noise`` [1, 5, *band] (the seed's single band draw), ``origins`` band-relative tile origins."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if model.training:
        raise ValueError("Sampling needs model.eval()")
    tile = _triple(tile, "tile")
    origins = [tuple(int(v) for v in origin) for origin in np.asarray(origins, np.int64).reshape(-1, 3)]
    if not origins:
        raise ValueError("At least one tile is needed")
    if len(set(origins)) != len(origins):
        raise ValueError("Duplicate tile origins")
    band = tuple(int(n) for n in condition.shape[2:])
    shape = (condition.shape[0], JOINT_CHANNELS, *band)
    if condition.shape[0] != 1:
        raise ValueError("The band sampler runs one case at a time")
    if tuple(initial_noise.shape) != shape or initial_noise.dtype != condition.dtype:
        raise ValueError("initial_noise must be the band's [1, 5, Z, Y, X] draw in the condition dtype")
    if tuple(edit.shape) != (1, *band) or tuple(scaffold.shape) != (1, NUM_CLASSES, *band):
        raise ValueError("F and the scaffold must cover the band")
    if bool(scaffold[:, 2:].any()) or not bool(((scaffold == 0) | (scaffold == 1)).all()) or not bool(
            (scaffold.sum(dim=1) == 1).all()):
        raise ValueError("The scaffold must be a one-hot of IDs 0 and 1 (no ID 2 or ID 3 through the lock)")
    for origin in origins:
        if min(origin) < 0 or any(o + n > b for o, n, b in zip(origin, tile, band)):
            raise ValueError("A tile leaves the band")
    device = condition.device
    edit = edit.bool().to(device)
    covered = coverage_of(origins, tile, band, device=device)
    if bool((edit & ~covered).any()):
        raise ValueError("An F voxel is covered by no tile")
    table = alphas.to(device=device, dtype=condition.dtype)
    steps = int(steps)
    if not 2 <= steps <= len(table):
        raise ValueError("steps must lie in [2, schedule length]")
    timetable = torch.linspace(len(table) - 1, 0, steps).round().long().tolist()
    epsilon = initial_noise.to(device)
    scaffold = scaffold.to(condition)
    clean_lock = torch.cat((torch.zeros_like(epsilon[:, :1]), scaffold), dim=1)
    window = torch.as_tensor(hann_window(tile), device=device)
    single = len(origins) == 1
    state = epsilon.clone()
    inside = covered[:, None]
    for index, timestep in enumerate(timetable):
        state = lock_outside(state, table[timestep], edit, scaffold, epsilon, arm=arm)
        _finite("locked state", state, index)
        t = torch.full((1,), timestep, dtype=torch.long, device=device)
        snapshot = state  # every tile of this timestep reads this same state
        predictions = []
        for origin in origins:
            sl = (slice(None), slice(None), *tile_slices(origin, tile))
            out = model(snapshot[sl], t, condition[sl], presence)
            _finite("residual prediction", out["residual"], index)
            _finite("mask logits", out["mask_logits"], index)
            r0 = out["residual"] if arm == "joint" else torch.zeros_like(out["residual"])
            predictions.append((r0, out["mask_logits"]))
        if single:  # bypass: the tile's own predictions, no window arithmetic
            sl = (slice(None), slice(None), *tile_slices(origins[0], tile))
            r0 = torch.zeros_like(state[:, :1])
            probabilities = scaffold.clone()
            r0[sl] = predictions[0][0]
            probabilities[sl] = predictions[0][1].softmax(dim=1)
        else:
            r0, logits, _, _ = merge_predictions(predictions, origins, tile, band, window=window, device=device)
            r0 = r0.to(state)
            probabilities = torch.where(inside, logits.softmax(dim=1).to(state), scaffold)
        _finite("merged residual", r0, index)
        _finite("merged probabilities", probabilities, index)
        previous = table[timetable[index + 1]] if index + 1 < steps else table.new_tensor(1.0)
        state = ddim_x0_step(state, r0, probabilities, alpha=table[timestep], previous_alpha=previous)
        locked_next = previous.sqrt() * clean_lock + (1.0 - previous).sqrt() * epsilon
        state = torch.where(inside, state, locked_next)
        _finite("next state", state, index)
    state = lock_outside(state, table.new_tensor(1.0), edit, scaffold, epsilon, arm=arm)
    _finite("final state", state, steps)
    residual, probabilities = state[:, :1], state[:, 1:]
    return {"residual": residual, "mask_probs": probabilities, "labels": probabilities.argmax(dim=1),
            "covered": covered, "steps_checked": steps, "tiles": len(origins)}


def _take(array, index, axis):
    return np.take(array, index, axis=axis)


def _step(image, region, c, axis):
    """Mean |image[c] - image[c - 1]| along ``axis`` over ``region`` (a plane mask), or None when empty."""
    if not region.any():
        return None
    diff = np.abs(_take(image, c, axis).astype(np.float64) - _take(image, c - 1, axis).astype(np.float64))
    return float(diff[region].mean())


def seam_report(image, base, edit, origins, tile=TILE, *, neighbours=2):
    """Per tile interface plane inside the band: the normal step of the output and of B, against nearby planes.

    ``image``, ``base`` [Z, Y, X] float on the band; ``edit`` F on the band; ``origins`` band-relative. A plane c on an
    axis lies between indices c - 1 and c. The region of a plane is F on both sides; neighbour planes c + k (0 < |k| <=
    ``neighbours``) use the same in-plane positions where F holds on both of their sides. ``seam_excess`` = (output
    step - output neighbour mean) - (B step - B neighbour mean). Returns ``{"planes": [...], "worst": plane or None}``.
    """
    image = np.asarray(image, np.float64)
    base = np.asarray(base, np.float64)
    edit = np.asarray(edit, bool)
    if image.shape != base.shape or image.shape != edit.shape or image.ndim != 3:
        raise ValueError("image, base and F must share one [Z, Y, X] band")
    tile = _triple(tile, "tile")
    origins = np.asarray(origins, np.int64).reshape(-1, 3)
    planes = []
    for axis in range(3):
        n = image.shape[axis]
        coords = sorted({int(o[axis]) for o in origins} | {int(o[axis]) + tile[axis] for o in origins})
        for c in (c for c in coords if 0 < c < n):
            region = _take(edit, c - 1, axis) & _take(edit, c, axis)
            row = {"axis": "ZYX"[axis], "plane": c, "voxels": int(region.sum()), "image_step": _step(image, region, c, axis),
                   "base_step": _step(base, region, c, axis)}
            near_i, near_b = [], []
            for k in range(-int(neighbours), int(neighbours) + 1):
                cc = c + k
                if k == 0 or not 1 <= cc < n:
                    continue
                near = region & _take(edit, cc - 1, axis) & _take(edit, cc, axis)
                value_i, value_b = _step(image, near, cc, axis), _step(base, near, cc, axis)
                if value_i is not None:
                    near_i.append(value_i)
                    near_b.append(value_b)
            row["image_neighbour_step"] = float(np.mean(near_i)) if near_i else None
            row["base_neighbour_step"] = float(np.mean(near_b)) if near_b else None
            if row["image_step"] is None or row["image_neighbour_step"] is None:
                row["seam_excess"] = None
                row["na_reason"] = "no F voxel on both sides of the plane" if row["image_step"] is None else (
                    "no neighbour plane with F on both sides")
            else:
                row["seam_excess"] = ((row["image_step"] - row["image_neighbour_step"])
                                      - (row["base_step"] - row["base_neighbour_step"]))
            planes.append(row)
    scored = [row for row in planes if row["seam_excess"] is not None]
    worst = max(scored, key=lambda row: (row["seam_excess"], row["axis"], row["plane"])) if scored else None
    return {"planes": planes, "worst": worst, "planes_scored": len(scored), "planes_na": len(planes) - len(scored)}
