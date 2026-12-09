"""EXP-2026-016 phase G: the skeletons, the free region U and the scored regions, from the pre-op scan only (CPU).

Card ``experiments/registry/EXP-2026-016.md`` §4 and §Frozen evaluation; settings in
``configs/experiments/EXP-2026-016.json`` (``geometry`` and ``metrics``). Arrays are [Z, Y, X] on the 1 mm frame
with a RAS (x, y, z) affine. Every mask is built on the full frame first and cut to the slab once at the end.
Nothing here reads a post-op image or label.

- ``SK``: the pre-op core K (IDs 1 and 3), the mask of test_r1's arm A.
- ``SS``: K moved 10 mm in the axial plane along one of 8 RAS directions, clipped to the pre-op foreground. A
  direction is valid when the moved skeleton keeps at least 90% of K's in-slab volume and P_S° and Q_S° each hold at
  least 30 valid voxels. Among the valid directions, the one with the largest share of pre-op f >= 0.5 in P_S° is
  chosen (a "bright background" proxy, not an anatomical rule); ties go to the earlier direction. None valid: NA.
- ``SE``: a rough prolate ellipsoid (semi-axes 2:1:1), a voxel adaptation of the resector of Pérez-García et al.
  (IJCARS 2021), not a reproduction. Long axis in the axial plane, perpendicular to K's in-plane principal axis (RAS
  x when K is nearly round); centre at K's in-slab centroid. ``SE = {r - 0.15 n <= tau}`` clipped to the foreground,
  largest 26-connected component kept, with ``n`` Gaussian-smoothed white noise (sigma 8 mm, mean 0 and SD 1 over
  the foreground, seed 2026 + case rank). ``tau`` by bisection to the in-slab volume of K; off by more than 2%: NA.
- ``U = dilate(K | valid SS | valid SE, 3 mm) & foreground``; the footprint is the latent cells U touches on the
  model grid, mapped back to the frame.
- Scored regions are eroded by 1.5 mm (Euclidean distance) on the full frame, cut to the slab, and kept inside the
  valid voxels (crop coverage and pre-op foreground); a region under 30 voxels is NA.

Skeletons are synthetic scenario masks (provenance ``synthetic``), never labels; a NA skeleton is never replaced by
K. Records hold counts, volumes and choices, never a patient ID.
"""
import hashlib
import math

import numpy as np
from scipy import ndimage

from .controls import frame_spacing
from .representation import crop_forward, make_crop_map
from .sampling import latent_support
from .scaffold import core_mask
from .working_grid import labels_back

DIRECTIONS = {"A": (0.0, 1.0), "AR": (1.0, 1.0), "R": (1.0, 0.0), "PR": (1.0, -1.0), "P": (0.0, -1.0),
              "PL": (-1.0, -1.0), "L": (-1.0, 0.0), "AL": (-1.0, 1.0)}  # (RAS x, RAS y), before normalization
NOISE_ARMS = ("N0", "SK", "SS", "SE")
ARMS = ("R",) + NOISE_ARMS
CELL = 8  # model-grid pixels per latent cell
_STRUCTURE_26 = np.ones((3, 3, 3), bool)


# ------------------------------------------------------------------------------------------- morphology ----

def _box(mask, pad):
    """Slices of ``mask``'s bounding box widened by ``pad`` voxels per axis (clipped), or None if it is empty."""
    found = ndimage.find_objects(np.asarray(mask, np.uint8))
    if not found or found[0] is None:
        return None
    return tuple(slice(max(s.start - int(p), 0), min(s.stop + int(p), n))
                 for s, p, n in zip(found[0], pad, mask.shape))


def erode_mm(mask, mm, spacing):
    """``X°``: voxels of ``mask`` farther than ``mm`` from every voxel outside it; the frame border counts as outside."""
    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape, bool)
    box = _box(mask, np.ceil(float(mm) / np.asarray(spacing, float)).astype(int) + 1)
    if box is None:
        return out
    part = np.pad(mask[box], 1)
    out[box] = ndimage.distance_transform_edt(part, sampling=spacing)[1:-1, 1:-1, 1:-1] > float(mm)
    return out


def dilate_mm(mask, mm, spacing):
    """Voxels within ``mm`` of ``mask``, ``mask`` included."""
    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape, bool)
    box = _box(mask, np.ceil(float(mm) / np.asarray(spacing, float)).astype(int) + 1)
    if box is None:
        return out
    out[box] = ndimage.distance_transform_edt(~mask[box], sampling=spacing) <= float(mm) + 1e-9
    return out


def shifted(mask, offset):
    """``mask`` moved by an integer ``(dz, dy, dx)``; voxels moved past the frame are dropped."""
    mask = np.asarray(mask)
    out = np.zeros_like(mask)
    source, target = [], []
    for step, size in zip(offset, mask.shape):
        step = int(step)
        source.append(slice(0, max(size - step, 0)) if step >= 0 else slice(min(-step, size), size))
        target.append(slice(min(step, size), size) if step >= 0 else slice(0, max(size + step, 0)))
    out[tuple(target)] = mask[tuple(source)]
    return out


def largest_component(mask):
    """The largest 26-connected component of ``mask``; ties go to the component met first in raster order."""
    mask = np.asarray(mask, bool)
    labels, count = ndimage.label(mask, structure=_STRUCTURE_26)
    if count == 0:
        return np.zeros(mask.shape, bool)
    sizes = np.bincount(labels.ravel())[1:]
    return labels == int(np.argmax(sizes)) + 1


def shift_offset(direction, mm, affine):
    """``((dz, dy, dx), length_mm)``: a move of ``mm`` along a RAS direction, rounded to voxels, in the axial plane."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction {direction!r}")
    x, y = DIRECTIONS[direction]
    ras = np.array([x, y, 0.0]) / math.hypot(x, y) * float(mm)
    rotation = np.asarray(affine, float)[:3, :3]
    steps = np.linalg.solve(rotation, ras)  # index steps along (x, y, z)
    offset = (0, int(np.rint(steps[1])), int(np.rint(steps[0])))  # array order, held in the axial plane
    length = float(np.linalg.norm(rotation @ np.array([offset[2], offset[1], 0.0])))
    return offset, length


def in_plane_axis(affine):
    """Unit (y, x) array direction of RAS x, projected on the axial plane: the fallback long axis of SE."""
    steps = np.linalg.solve(np.asarray(affine, float)[:3, :3], np.array([1.0, 0.0, 0.0]))
    axis = np.array([steps[1], steps[0]])
    return axis / np.linalg.norm(axis)


def smooth_noise(shape, spacing, sigma_mm, seed, foreground):
    """White noise from ``seed``, Gaussian-smoothed (``sigma_mm``), standardized over ``foreground``: float32."""
    white = np.random.default_rng(int(seed)).standard_normal(shape, dtype=np.float32)
    sigma = [float(sigma_mm) / float(s) for s in spacing]
    smooth = ndimage.gaussian_filter(white, sigma=sigma, mode="reflect")
    values = smooth[np.asarray(foreground, bool)].astype(np.float64)
    spread = float(values.std())
    if not spread > 0:
        raise ValueError("The smoothed noise is constant over the foreground")
    return ((smooth - float(values.mean())) / spread).astype(np.float32)


# ------------------------------------------------------------------------------------------- the grid ----

def grid_mask(slab_mask, crop):
    """A slab mask on the model grid (nearest neighbour, as ``SlabSampler`` maps its regions): [L, out_px, out_px]."""
    return crop_forward(np.asarray(slab_mask).astype(np.uint8), crop).astype(bool)


def latent_cells(slab_mask, crop):
    """Latent cells the slab mask touches on the model grid: bool [L, h, w], as ``SlabSampler.support``."""
    return latent_support(grid_mask(slab_mask, crop), cell=CELL).numpy()[:, 0]


def footprint(slab_mask, crop, frame_hw):
    """The frame voxels of the latent cells ``slab_mask`` touches: the region the sampler actually generates."""
    cells = latent_cells(slab_mask, crop)
    pixels = np.repeat(np.repeat(cells, CELL, axis=1), CELL, axis=2).astype(np.uint8)
    return labels_back(pixels, crop, frame_hw).astype(bool)


def differing_cells(a, b, crop):
    """Latent cells where two slab masks differ on the model grid."""
    changed = grid_mask(a, crop) ^ grid_mask(b, crop)
    return int(latent_support(changed, cell=CELL).sum())


def seam_shell(region, valid, width):
    """Per axial slice: voxels within ``width`` voxels of the region's in-plane border, valid and with 4 valid
    in-plane neighbours (where central differences are defined)."""
    region, valid = np.asarray(region, bool), np.asarray(valid, bool)
    plane = np.zeros((3, 3, 3), bool)
    plane[1] = True
    grown = ndimage.binary_dilation(region, structure=plane, iterations=int(width))
    shrunk = ndimage.binary_erosion(region, structure=plane, iterations=int(width), border_value=0)
    defined = valid.copy()
    defined[:, 1:, :] &= valid[:, :-1, :]
    defined[:, :-1, :] &= valid[:, 1:, :]
    defined[:, :, 1:] &= valid[:, :, :-1]
    defined[:, :, :-1] &= valid[:, :, 1:]
    defined[:, (0, -1), :] = False
    defined[:, :, (0, -1)] = False
    return grown & ~shrunk & defined


# ------------------------------------------------------------------------------------------- skeletons ----

def _volume(mask, voxel_ml):
    return round(float(np.asarray(mask, bool).sum()) * voxel_ml, 4)


def shift_skeleton(core, foreground, f_pre, valid_slab, zs, affine, spacing, cfg):
    """``(SS full frame or None, record)``: every direction tried in the registered order, and the choice."""
    geometry = cfg["geometry"]
    shift, erode, floor = geometry["shift"], geometry["erode_mm"], geometry["min_region_voxels"]
    in_slab = int(core[zs].sum())
    tried, best = [], None
    for name in shift["directions"]:
        offset, length = shift_offset(name, shift["mm"], affine)
        moved = shifted(core, offset) & foreground
        kept = float(moved[zs].sum()) / in_slab
        p_region = erode_mm(moved & ~core, erode, spacing)[zs] & valid_slab
        q_region = erode_mm(core & ~moved, erode, spacing)[zs] & valid_slab
        bright = float((f_pre[zs][p_region] >= shift["bright_f"]).mean()) if p_region.any() else None
        ok = kept >= shift["min_kept_fraction"] and p_region.sum() >= floor and q_region.sum() >= floor
        tried.append({"direction": name, "offset_zyx": list(offset), "length_mm": round(length, 3),
                      "kept_fraction": round(kept, 4), "p_voxels": int(p_region.sum()),
                      "q_voxels": int(q_region.sum()), "bright_share": None if bright is None else round(bright, 4),
                      "valid": bool(ok)})
        if ok and (best is None or bright > best[0]):  # strictly larger: ties keep the earlier direction
            best = (bright, name, moved)
    record = {"tried": tried, "valid": best is not None}
    if best is None:
        record["na_reason"] = "no direction keeps 90% of K's in-slab volume with P_S and Q_S of 30 voxels"
        return None, record
    record["direction"] = best[1]
    return best[2], record


def ellipse_skeleton(core, foreground, zs, affine, spacing, rank, cfg):
    """``(SE full frame or None, record)``: the rough ellipsoid matched to K's in-slab volume, or NA."""
    ellipse = cfg["geometry"]["ellipse"]
    spacing = np.asarray(spacing, float)
    target = int(core[zs].sum())
    points = np.argwhere(core[zs]).astype(np.float64)
    points[:, 0] += zs.start
    points *= spacing  # mm along (z, y, x)
    centre = points.mean(axis=0)
    covariance = np.cov(points[:, 1:].T) if len(points) > 2 else np.zeros((2, 2))
    values, vectors = np.linalg.eigh(covariance)  # ascending eigenvalues
    if values[0] > 0:
        ratio = float(values[1] / values[0])
    else:
        ratio = math.inf if values[1] > 0 else 1.0
    fallback = not ratio >= ellipse["pca_degenerate_ratio"]
    long_axis = in_plane_axis(affine) if fallback else vectors[:, 0]  # perpendicular to K's principal axis
    short_axis = np.array([-long_axis[1], long_axis[0]])
    volume_mm3 = float(core.sum()) * float(np.prod(spacing))
    ratios = [float(v) for v in ellipse["ratio"]]
    b0 = (3.0 * volume_mm3 / (4.0 * math.pi * ratios[0] * ratios[1] * ratios[2])) ** (1.0 / 3.0)
    semi = [r * b0 for r in ratios]  # long (in plane), short (in plane), z
    record = {"b0_mm": round(b0, 3), "semi_axes_mm": [round(v, 3) for v in semi],
              "pca_ratio": round(ratio, 4) if math.isfinite(ratio) else None, "fallback_axis": bool(fallback),
              "long_axis_yx": [round(float(a), 4) for a in long_axis], "target_voxels": target,
              "seed": int(ellipse["seed_base"]) + int(rank)}

    zz, yy, xx = (np.arange(n, dtype=np.float32) * np.float32(d) for n, d in zip(core.shape, spacing))
    dz = (zz - np.float32(centre[0]))[:, None, None]
    dy = (yy - np.float32(centre[1]))[None, :, None]
    dx = (xx - np.float32(centre[2]))[None, None, :]
    u = dy * np.float32(long_axis[0]) + dx * np.float32(long_axis[1])
    v = dy * np.float32(short_axis[0]) + dx * np.float32(short_axis[1])
    field = np.sqrt((u / np.float32(semi[0])) ** 2 + (v / np.float32(semi[1])) ** 2 + (dz / np.float32(semi[2])) ** 2)
    del u, v
    field -= np.float32(ellipse["roughness"]) * smooth_noise(core.shape, spacing, ellipse["sigma_mm"],
                                                              record["seed"], foreground)

    def in_slab(tau, where=None):
        """``(in-slab voxels, component)`` of the largest component of the field below ``tau`` (in ``where``)."""
        box = where or tuple(slice(0, n) for n in core.shape)
        part = largest_component((field[box] <= np.float32(tau)) & foreground[box])
        lo, hi = zs.start - box[0].start, zs.stop - box[0].start
        return int(part[max(lo, 0): max(hi, 0)].sum()), part

    tau_hi = 1.0
    while in_slab(tau_hi)[0] < target and tau_hi < ellipse["max_tau"]:
        tau_hi *= 2.0
    box = _box((field <= np.float32(tau_hi)) & foreground, (1, 1, 1))
    if box is None or in_slab(tau_hi, box)[0] < target:
        record.update(valid=False, na_reason="the ellipsoid cannot reach K's in-slab volume inside the foreground")
        return None, record
    lo, hi = float(field[box].min()) - 1e-6, float(tau_hi)
    size = in_slab(hi, box)[0]
    best = (abs(size - target) / target, hi, size)
    iterations = 0
    while iterations < ellipse["max_iterations"] and hi - lo > 1e-7:
        iterations += 1
        mid = 0.5 * (lo + hi)
        size = in_slab(mid, box)[0]
        error = abs(size - target) / target
        if error < best[0] or (error == best[0] and mid < best[1]):  # the closest; ties to the smaller tau
            best = (error, mid, size)
        if size < target:
            lo = mid
        else:
            hi = mid
    error, tau, size = best
    skeleton = np.zeros(core.shape, bool)
    skeleton[box] = in_slab(tau, box)[1]
    record.update(tau=round(float(tau), 6), iterations=iterations, in_slab_voxels=int(size),
                  relative_error=round(float(error), 5), total_voxels=int(skeleton.sum()))
    if error > ellipse["volume_tolerance"]:
        record.update(valid=False, na_reason=f"in-slab volume off by {error:.4f} > {ellipse['volume_tolerance']}")
        return None, record
    inside = np.argwhere(skeleton[zs]).astype(np.float64)
    inside[:, 0] += zs.start
    offset = float(np.linalg.norm(inside.mean(axis=0) * spacing - centre))
    record.update(valid=True, centroid_offset_mm=round(offset, 3))
    return skeleton, record


# ------------------------------------------------------------------------------------------- one case ----

def case_geometry(arrays, slab_start, slices, *, level, rank, cfg, crop_mm, out_px, edit_region=None):
    """Phase G of one case: ``(masks, record)``.

    ``masks`` holds slab arrays: the arms' fixed masks (``mask_<arm>``, uint8), the valid skeletons
    (``skeleton_<arm>``), U, the footprints, the scored regions (``region_<name>``) and the descriptive regions
    (bool). ``level`` is ``cavity_test.test_inputs``' ``{"mu", "brain", ...}``; ``edit_region`` is test_r1's slab
    region E (``test_inputs(...)["image_region"]``), whose footprint R's descriptive metrics use. ``record`` holds
    counts, volumes, choices and NA reasons; ``record["arms"]`` lists the noise arms that run. A NA skeleton has no
    mask, stays out of U and its arm does not run.
    """
    geometry, metrics = cfg["geometry"], cfg["metrics"]
    pre_label = np.asarray(arrays["pre_label"])
    foreground = np.asarray(arrays["pre_foreground"], bool)
    pre = np.asarray(arrays["pre_image"], np.float32)
    affine = np.asarray(arrays["frame_affine"], float)
    spacing = frame_spacing(affine)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    zs = slice(int(slab_start), int(slab_start) + int(slices))
    if zs.start < 0 or int(slices) < 1 or zs.stop > pre_label.shape[0]:
        raise ValueError(f"The slab {zs} does not fit the frame's {pre_label.shape[0]} slices")
    core = core_mask(pre_label)
    if not core[zs].any():
        raise ValueError("No pre-op core in the slab")
    crop = make_crop_map(foreground, crop_mm=crop_mm, out_px=out_px)
    frame_hw = tuple(pre_label.shape[1:])
    valid = crop["covered_yx"][None] & foreground[zs]
    scale = float(level["brain"]) - float(level["mu"])
    f_pre = (pre - np.float32(level["mu"])) / np.float32(scale)
    record = {"slab_start": zs.start, "slices": int(slices), "spacing_zyx_mm": [float(v) for v in spacing],
              "voxel_ml": voxel_ml, "level": {k: float(level[k]) for k in ("mu", "brain", "value", "f") if k in level},
              "scale": scale, "crop_excluded_foreground_voxels": int(crop["excluded_foreground_voxels"]),
              "K": {"in_slab_voxels": int(core[zs].sum()), "in_slab_ml": _volume(core[zs], voxel_ml),
                    "total_ml": _volume(core, voxel_ml)}, "na": {}}

    skeletons = {"SK": core}
    skeletons["SS"], record["SS"] = shift_skeleton(core, foreground, f_pre, valid, zs, affine, spacing, cfg)
    skeletons["SE"], record["SE"] = ellipse_skeleton(core, foreground, zs, affine, spacing, rank, cfg)
    for name in ("SS", "SE"):
        if skeletons[name] is None:
            record["na"][name] = record[name].get("na_reason", "not valid")
            continue
        cells = differing_cells(core[zs], skeletons[name][zs], crop)
        record[name].update(differing_latent_cells=cells, in_slab_ml=_volume(skeletons[name][zs], voxel_ml))
        if cells == 0:
            record[name]["valid"] = False
            record["na"][name] = record[name]["na_reason"] = "the same latent cells as SK on the model grid"
            skeletons[name] = None

    union = core.copy()
    for name in ("SS", "SE"):
        if skeletons[name] is not None:
            union |= skeletons[name]
    masks = {"U": (dilate_mm(union, geometry["u_dilate_mm"], spacing) & foreground)[zs], "valid": valid}
    outside = int((masks["U"] & ~crop["covered_yx"][None]).sum())
    masks["footprint_U"] = footprint(masks["U"], crop, frame_hw)
    record["U"] = {"in_slab_ml": _volume(masks["U"], voxel_ml), "outside_coverage_voxels": outside,
                   "latent_cells": int(latent_cells(masks["U"], crop).sum()),
                   "footprint_ml": _volume(masks["footprint_U"], voxel_ml)}
    if outside:
        record["na"]["case"] = "U leaves the crop coverage"
    if edit_region is not None:
        edit_region = np.asarray(edit_region, bool)
        masks["footprint_E"] = footprint(edit_region, crop, frame_hw)
        record["E"] = {"latent_cells": int(latent_cells(edit_region, crop).sum()),
                       "footprint_ml": _volume(masks["footprint_E"], voxel_ml)}
    masks["mask_N0"] = np.zeros(masks["U"].shape, np.uint8)
    for name, skeleton in skeletons.items():
        if skeleton is not None:
            masks[f"skeleton_{name}"] = skeleton[zs]
            masks[f"mask_{name}"] = skeleton[zs].astype(np.uint8)  # ID 1 (cavity) on the skeleton, 0 elsewhere

    erode, floor = geometry["erode_mm"], geometry["min_region_voxels"]
    regions = {"K": core}
    for name, short in (("SS", "S"), ("SE", "E")):
        skeleton = skeletons[name]
        if skeleton is not None:
            regions.update({f"P_{short}": skeleton & ~core, f"Q_{short}": core & ~skeleton, f"own_{name}": skeleton})
    record["regions"] = {}
    for name, region in regions.items():
        region = erode_mm(region, erode, spacing)[zs] & valid
        voxels = int(region.sum())
        entry = {"voxels": voxels, "ml": _volume(region, voxel_ml),
                 "latent_cells": int(latent_cells(region, crop).sum())}
        if voxels < floor:
            entry["na_reason"] = f"{voxels} voxels < {floor}"
            region = np.zeros_like(region)
        record["regions"][name] = entry
        masks[f"region_{name}"] = region

    tissue = valid & (pre_label[zs] == 0)
    reference = {"R": core, "N0": core, "SK": core, "SS": skeletons["SS"], "SE": skeletons["SE"]}
    for arm, skeleton in reference.items():
        place = "footprint_E" if arm == "R" else "footprint_U"
        if skeleton is None or place not in masks:
            continue
        near = dilate_mm(skeleton, metrics["tissue_skeleton_distance_mm"], spacing)[zs]
        masks[f"tissue_{arm}"] = masks[place] & tissue & ~near
    for name in ("U", "E"):
        place = f"footprint_{name}"
        if place in masks:
            masks[f"far_{name}"] = valid & ~dilate_mm(masks[place], metrics["drift_distance_mm"], spacing)
            masks[f"shell_{name}"] = seam_shell(masks[place], valid, metrics["seam_shell_voxels"])

    on = np.zeros(int(slices), bool)
    for skeleton in skeletons.values():
        if skeleton is not None:
            on |= skeleton[zs].any(axis=(1, 2))
    record["cavity_prompt_slices"] = [int(k) for k in np.flatnonzero(on)]
    record["arms"] = [] if "case" in record["na"] else [a for a in NOISE_ARMS if a == "N0" or skeletons[a] is not None]
    record["arrays_sha256"] = arrays_sha256(masks)
    return masks, record


def dark_fill(pre_slab, masks, mu):
    """The CPU baseline of each noise arm: the pre-op slab with the arm's skeleton set to ``mu`` (f = 0); N0 is
    the pre-op slab itself. Only arms with a valid skeleton are returned."""
    pre_slab = np.asarray(pre_slab, np.float32)
    out = {"N0": pre_slab.copy()}
    for arm in ("SK", "SS", "SE"):
        key = f"skeleton_{arm}"
        if key in masks:
            out[arm] = np.where(masks[key], np.float32(mu), pre_slab).astype(np.float32)
    return out


def arrays_sha256(arrays):
    """SHA-256 over the names, dtypes, shapes and bytes of a dict of arrays, in name order (independent of files)."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()
