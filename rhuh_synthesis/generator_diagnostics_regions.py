"""CPU regions, oracle cells and descriptive readouts (EXP-2026-014-A1-GENERATOR-DIAGNOSTICS).

Every region is fixed from PRE inputs, the saved parent family, the recipe's own fill ramp
or the POST validity masks, never from a generated or decoded output. Distances are
physical millimetres (3-D Euclidean transform); volumes are mL. No number here is a
clinical pass rule. NA keeps its reason and is never replaced by zero.

Frame arrays are ZYX on the export grid. Readouts work on the family slab ``family.zs``,
which holds F, U and every region below.
"""
import math

import numpy as np
from scipy import ndimage

from . import scaffold_conditioning as SC
from . import text3d_review as R
from .centroid_geometry import centroid_ras, translate_template
from .evaluation import _SLICE_SQUARE, _ssim_map, roi_mae, roi_ssim
from .representation import crop_forward, make_crop_map
from .scaffold import core_mask, ramp
from .working_grid import image_back

NEAR_MM = 10.0
MIN_VOXELS = 500
DETAIL_FLOOR = 0.001
PARTIAL = "PARTIAL_SUPPORT_DESCRIPTIVE"
REGIONS = ("core", "fill_ramp", "G", "G_near", "G_far", "F", "F_weight1", "F_transition", "preserve")
_CROSS = ndimage.generate_binary_structure(3, 1)
_SSIM = {"window": 7, "data_range": 1.0, "k1": 0.01, "k2": 0.03, "erosion_px": 3}


def _ml(voxels, spacing):
    return float(voxels) * float(np.prod(spacing)) / 1000.0


def _ratio(numerator, denominator):
    return None if not denominator else float(numerator) / float(denominator)


def slab(volume, family):
    """The family slab ``[L,H,W]`` of a full-frame array (a view, not a copy)."""
    return np.asarray(volume)[family.zs]


# ----------------------------------------------------------------------------------------- fill and regions ----

def fill_weight(arrays):
    """The initializer's own fill weight: C4's ramp around the PRE core, as ``cavity_level.level_image``."""
    return ramp(core_mask(arrays["pre_label"]), SC.spacing_of(arrays))


def check_fill_source(family, arrays, level_f):
    """Rebuild the family source from the fill weight; the D0a footprint is only valid if it is exact."""
    weight = fill_weight(arrays)
    mu, brain = family.levels
    value = mu + float(level_f) * (brain - mu)
    pre = np.asarray(arrays["pre_image"], np.float32)
    rebuilt = ((1.0 - weight) * pre + weight * float(value)).astype(np.float32)
    difference = float(np.max(np.abs(rebuilt - family.source)))
    return weight, {"fill_value": float(value), "levels_mu_brain": [float(mu), float(brain)],
                    "level_f": float(level_f), "source_rebuild_max_abs": difference,
                    "source_rebuild_exact": difference == 0.0,
                    "fill_rule": "cavity_level.level_image: (1-w)*PRE + w*value, w = scaffold.ramp(PRE core IDs 1/3)"}


def build_regions(family, arrays, weight, *, scenario_R=None, near_mm=NEAR_MM):
    """Fixed full-frame regions; core, fill ramp and G partition F inside U and the PRE support.

    ``G = F & U & PRE support & (fill weight == 0)``; G_near/G_far split G at ``near_mm`` of 3-D
    distance from the PRE core. ``scenario_R`` maps names to R masks reported as ``G_and_R_<name>``.
    """
    support, coverage, field = family.support, family.coverage, family.field
    inside = field & coverage & support
    footprint = weight > 0
    near = SC.distance_within(family.core, family.spacing, near_mm) <= float(near_mm) + 1e-9
    G = inside & ~footprint
    regions = {"core": family.core & coverage & support,
               "fill_ramp": inside & footprint & ~family.core,
               "G": G, "G_near": G & near, "G_far": G & ~near, "F": inside,
               "F_weight1": inside & (family.weight >= 1),
               "F_transition": inside & (family.weight > 0) & (family.weight < 1),
               "preserve": coverage & support & ~field}
    for name, mask in (scenario_R or {}).items():
        regions["G_and_R_" + name] = G & np.asarray(mask, bool)
    spacing = family.spacing
    pre = np.asarray(arrays["pre_image"], np.float32)
    in_G = np.abs(family.source - pre)[G]
    partition = regions["core"] | regions["fill_ramp"] | G
    record = {
        "near_far_mm": float(near_mm),
        "volumes_ml": {name: _ml(mask.sum(), spacing) for name, mask in regions.items()},
        "voxels": {name: int(mask.sum()) for name, mask in regions.items()},
        "frame_ml": {"PRE_core": _ml(family.core.sum(), spacing), "F_field": _ml(field.sum(), spacing),
                     "fill_footprint_frame": _ml(footprint.sum(), spacing),
                     "fill_footprint_in_F_inside": _ml((footprint & inside).sum(), spacing),
                     "fill_footprint_outside_F_inside": _ml((footprint & ~inside).sum(), spacing),
                     "union_R": _ml(family.union.sum(), spacing)},
        "ratios": {"G_over_F_inside": _ratio(G.sum(), inside.sum()),
                   "core_over_F_inside": _ratio(regions["core"].sum(), inside.sum()),
                   "fill_footprint_in_F_over_F_inside": _ratio((footprint & inside).sum(), inside.sum()),
                   "F_field_over_PRE_core": _ratio(field.sum(), family.core.sum())},
        "denominators": {"F_inside": "F & U & PRE support", "PRE_core": "IDs 1/3, whole frame",
                         "fill_footprint": "fill weight > 0 (core + C4 ramp), whole frame"},
        "partition_exact": bool(np.array_equal(partition, inside)),
        "source_equals_PRE_in_G_max_abs": float(in_G.max()) if in_G.size else None,
        "source_equals_PRE_in_G": bool(in_G.size == 0 or in_G.max() <= 1e-6),
        "inside_family_slab": bool(not inside[:family.zs.start].any() and not inside[family.zs.stop:].any()),
        "G_definition": "F & U & PRE support & fill_weight == 0; distance from PRE core, 3-D, mm",
        "reading": "G is where the initializer kept PRE; it is not a no-change contract region",
    }
    return regions, record


def post_validity(arrays):
    """``post_support & post_foreground & finite``: FOV and preprocessing foreground stay distinct."""
    fov = np.asarray(arrays["post_support"]).astype(bool)
    foreground = np.asarray(arrays["post_foreground"]).astype(bool)
    finite = np.isfinite(arrays["post_image"])
    return fov & foreground & finite, {"fov": fov, "foreground": foreground, "finite": finite}


def validity_record(mask, parts, spacing):
    """How much of a fixed region lacks POST data, by reason; zero-valued POST inside it stays valid."""
    mask = np.asarray(mask, bool)
    n = int(mask.sum())
    outside_fov = int((mask & ~parts["fov"]).sum())
    no_foreground = int((mask & parts["fov"] & ~parts["foreground"]).sum())
    nonfinite = int((mask & parts["fov"] & parts["foreground"] & ~parts["finite"]).sum())
    return {"voxels": n, "ml": _ml(n, spacing), "outside_fov": outside_fov,
            "in_fov_not_foreground": no_foreground, "nonfinite": nonfinite,
            "missing_fraction": _ratio(outside_fov + no_foreground + nonfinite, n)}


# ------------------------------------------------------------------------------------------- latent grid ----

def to_grid(mask_frame, family):
    """Frame mask -> crop pixels on the family slab, nearest neighbour as the sampler's edit region."""
    mask_frame = np.asarray(mask_frame)
    if mask_frame.shape != family.core.shape:
        raise ValueError("to_grid needs a full-frame mask, not a slab")
    return crop_forward(mask_frame[family.zs].astype(np.uint8), family.crop).astype(bool)


def blocks(grid, cell, how):
    length, height, width = grid.shape
    view = np.asarray(grid).reshape(length, height // cell, cell, width // cell, cell)
    if how == "all":
        return view.all(axis=(2, 4))
    if how == "any":
        return view.any(axis=(2, 4))
    return view.mean(axis=(2, 4), dtype=np.float64)


def frame_support(cells, family, cell=8):
    """Frame voxels (full frame) whose every covering crop pixel lies in ``cells`` [L,h,w]."""
    pixels = np.repeat(np.repeat(np.asarray(cells, bool), cell, axis=1), cell, axis=2).astype(np.float32)
    fraction = image_back(pixels, family.crop, family.core.shape[1:])
    support = np.zeros(family.core.shape, bool)
    support[family.zs] = np.nan_to_num(fraction, nan=0.0) >= 1.0
    return support


def edit_cells(family, cell=8):
    """The sampler's edit region: latent cells that any F pixel of the family slab touches."""
    return blocks(to_grid(family.field, family), cell, "any")


def oracle_cells(family, arrays, cell=8):
    """Edit cells whose whole 8x8 block is POST-valid; the rest keep the PRE-fill initializer.

    Returns ``(inserted [L,h,w] bool, full-frame support of inserted cells, record)``.
    """
    valid, parts = post_validity(arrays)
    edit = edit_cells(family, cell)
    valid_grid = to_grid(valid, family)
    full = blocks(valid_grid, cell, "all")
    inserted = edit & full
    missing = edit & ~full
    fov_all = blocks(to_grid(parts["fov"], family), cell, "all")
    fov_fg_all = blocks(to_grid(parts["fov"] & parts["foreground"], family), cell, "all")
    any_valid = blocks(valid_grid, cell, "any")
    support = frame_support(inserted, family, cell)
    spacing = family.spacing
    field = family.field & family.coverage & family.support
    core = family.core & family.coverage & family.support
    n_edit, n_missing = int(edit.sum()), int(missing.sum())
    record = {
        "rule": "insert the POST posterior mean only in edit cells whose whole 8x8 block is post_support & "
                "post_foreground & finite; other edit cells keep the PRE-fill initializer",
        "edit_cells": n_edit, "inserted_cells": int(inserted.sum()), "missing_cells": n_missing,
        "missing_cell_fraction": _ratio(n_missing, n_edit),
        "missing_cells_any_pixel_outside_fov": int((missing & ~fov_all).sum()),
        "missing_cells_in_fov_any_pixel_not_foreground": int((missing & fov_all & ~fov_fg_all).sum()),
        "missing_cells_nonfinite_only": int((missing & fov_fg_all).sum()),
        "missing_cells_partially_valid_block_rule": int((missing & any_valid).sum()),
        "missing_cells_without_valid_pixel": int((missing & ~any_valid).sum()),
        "F_voxels": validity_record(field, parts, spacing),
        "PRE_core_voxels": validity_record(core, parts, spacing),
        "inserted_support_ml": _ml(support.sum(), spacing),
        "F_fraction_in_inserted_support": _ratio((support & field).sum(), field.sum()),
        "PRE_core_fraction_in_inserted_support": _ratio((support & core).sum(), core.sum()),
        "status": ("NO_ORACLE_CELLS" if not inserted.any() else
                   "PARTIAL_ORACLE_COVERAGE" if n_missing else "FULL_ORACLE_COVERAGE"),
        "claim_scope": "oracle effect only on the inserted support; no full-F oracle claim when partial",
    }
    return inserted, support, record


def latent_weights(roi_frame, valid_frame, family, cell=8):
    """Block fraction of a frame ROI per latent cell, kept only where the whole block is valid."""
    fraction = blocks(to_grid(roi_frame, family), cell, "mean")
    eligible = blocks(to_grid(valid_frame, family), cell, "all")
    weights = np.where(eligible, fraction, 0.0)
    total, kept = float(fraction.sum()), float(weights.sum())
    return weights, {"cells": int((weights > 0).sum()), "weight_sum": kept, "roi_weight_total": total,
                     "excluded_roi_fraction": _ratio(total - kept, total),
                     "status": "" if kept > 0 else "NA_EMPTY_WEIGHT"}


def weighted_mse(a, b, weights):
    """Mean over four channels per cell, then the weight-normalized mean; None for zero weight."""
    total = float(np.sum(weights))
    if total <= 0:
        return None
    error = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean(axis=1)
    return float(np.sum(error * weights) / total)


def slice_mse(a, b, weights):
    """Per-slice version of ``weighted_mse``; NaN for slices without weight."""
    error = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean(axis=1)
    totals = np.asarray(weights).sum(axis=(1, 2))
    sums = (error * weights).sum(axis=(1, 2))
    return np.where(totals > 0, sums / np.where(totals > 0, totals, 1.0), np.nan)


def weighted_rms(value, weights):
    """Root of the weighted mean square over four channels; None for zero weight."""
    total = float(np.sum(weights))
    if total <= 0:
        return None
    square = (np.asarray(value, np.float64) ** 2).mean(axis=1)
    return float(math.sqrt(np.sum(square * weights) / total))


# -------------------------------------------------------------------------------------- frame comparisons ----

def _second(f, points, axis):
    """|f - (f_previous + f_next) / 2| at ``points`` along ``axis``; neighbours exist and are usable."""
    low, high = list(points), list(points)
    low[axis], high[axis] = points[axis] - 1, points[axis] + 1
    return np.abs(f[points] - .5 * (f[tuple(low)] + f[tuple(high)]))


def _texture(f, roi):
    """The TV review's half-second-difference readout (EXP-012/013 formula) on fixed voxels."""
    points = np.nonzero(roi)
    if not points[0].size:
        return {"roughness_z": None, "roughness_z_p95": None, "detail_yx": None}
    z = _second(f, points, 0)
    yx = np.concatenate([_second(f, points, 1), _second(f, points, 2)])
    return {"roughness_z": float(np.median(z)), "roughness_z_p95": float(np.percentile(z, 95)),
            "detail_yx": float(np.median(yx))}


class Comparison:
    """One (prediction, reference, validity) pair read on many fixed regions of the same slab.

    SSIM equals ``evaluation.roi_ssim(pred, ref, roi & usable, usable)`` and MAE equals
    ``roi_mae`` on that ROI; per-slice SSIM maps are shared across regions. ``usable`` is the
    given validity with finite prediction and reference. A region measured on fewer voxels
    than it holds is ``PARTIAL_SUPPORT_DESCRIPTIVE``; under ``MIN_VOXELS`` measured voxels it is
    NA. Texture uses voxels whose six face neighbours are usable (never wrapped or zero-filled).
    """

    def __init__(self, pred, ref, valid, levels, *, texture=True):
        self.pred = np.asarray(pred, np.float64)
        self.ref = np.asarray(ref, np.float64)
        if self.pred.shape != self.ref.shape or np.shape(valid) != self.pred.shape or self.pred.ndim != 3:
            raise ValueError("Comparison needs equal [L,H,W] prediction, reference and validity")
        self.usable = np.asarray(valid, bool) & np.isfinite(self.pred) & np.isfinite(self.ref)
        self.levels, self.texture = levels, texture
        self._maps, self._f = {}, None
        if texture:
            mu, brain = levels
            if not (math.isfinite(mu) and math.isfinite(brain) and brain > mu):
                raise ValueError("Texture needs finite PRE levels with brain > mu")
            self.texture_ok = ndimage.binary_erosion(self.usable, structure=_CROSS, border_value=0)

    def _scaled(self):
        if self._f is None:
            mu, brain = self.levels
            scale = lambda x: (np.where(self.usable, x, 0.0) - mu) / (brain - mu)
            self._f = scale(self.pred), scale(self.ref)
        return self._f

    def _ssim(self, measured):
        total, count = 0.0, 0
        for z in np.flatnonzero(measured.any(axis=(1, 2))):
            if z not in self._maps:
                support = self.usable[z]
                eroded = ndimage.binary_erosion(support, structure=_SLICE_SQUARE,
                                                iterations=_SSIM["erosion_px"], border_value=0)
                x = np.where(support, self.pred[z], 0.0)
                y = np.where(support, self.ref[z], 0.0)
                self._maps[z] = (_ssim_map(x, y, _SSIM["window"], _SSIM["data_range"], _SSIM["k1"], _SSIM["k2"]),
                                 eroded)
            score, eroded = self._maps[z]
            centres = measured[z] & eroded
            n = int(np.count_nonzero(centres))
            if n:
                total += float(score[centres].sum())
                count += n
        return (total / count, "") if count else (None, "empty_valid_support")

    def read(self, roi, *, min_voxels=MIN_VOXELS):
        roi = np.asarray(roi, bool)
        if roi.shape != self.pred.shape:
            raise ValueError("ROI must be on the comparison slab")
        measured = roi & self.usable
        n_roi, n = int(roi.sum()), int(measured.sum())
        row = {"roi_voxels": n_roi, "measured_voxels": n, "support_fraction": _ratio(n, n_roi),
               "mae": None, "ssim": None, "ssim_na_reason": "", "status": "", "na_reason": ""}
        if n_roi == 0:
            return dict(row, status="NA", na_reason="empty_roi")
        if n < min_voxels:
            return dict(row, status="NA", na_reason=f"measured_under_{min_voxels}")
        row["status"] = "FULL" if n == n_roi else PARTIAL
        row["mae"] = float(np.mean(np.abs(self.pred[measured] - self.ref[measured])))
        row["ssim"], row["ssim_na_reason"] = self._ssim(measured)
        if self.texture:
            tex = measured & self.texture_ok
            fp, fr = self._scaled()
            pred, ref = _texture(fp, tex), _texture(fr, tex)
            row.update(texture_voxels=int(tex.sum()),
                       **{"pred_" + key: value for key, value in pred.items()},
                       **{"ref_" + key: value for key, value in ref.items()})
            for key in ("detail_yx", "roughness_z"):
                a, b = pred[key], ref[key]
                row[key + "_ratio"] = a / b if a is not None and b is not None and b >= DETAIL_FLOOR else None
                row[key + "_ratio_na_reason"] = ("" if row[key + "_ratio"] is not None
                                                 else "reference_below_inherited_0.001f_floor_or_NA")
        return row

    def read_all(self, regions, **context):
        """One row per named slab region, each carrying ``context``."""
        return [dict(context, region=name, **self.read(mask)) for name, mask in regions.items()]


def historical_core(image, validity, family, arrays):
    """The parent reader's common PRE-core MAE/SSIM against POST (>=500 voxels, <=5% missing)."""
    roi, usable, coverage = R._reference_roi({"family": family, "arrays": arrays})
    row = dict(coverage)
    valid = usable & np.asarray(validity, bool) & np.isfinite(image) & np.isfinite(arrays["post_image"])
    for name, function in (("mae", roi_mae), ("ssim", roi_ssim)):
        value, reason = ((None, coverage["input_na_reason"]) if coverage["input_na_reason"]
                         else function(image, arrays["post_image"], roi, valid))
        row[name] = None if value is None or not math.isfinite(value) else float(value)
        row[name + "_na_reason"] = reason
    return row


def intensity(image, roi):
    """Distribution of finite values in a fixed ROI; exact zeros and ones are counted, not reclassified."""
    values = np.asarray(image, np.float64)[np.asarray(roi, bool)]
    values = values[np.isfinite(values)]
    if not values.size:
        return {"voxels": 0}
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {"voxels": int(values.size), "mean": float(values.mean()), "median": float(q[2]),
            "p05": float(q[0]), "p25": float(q[1]), "p75": float(q[3]), "p95": float(q[4]),
            "min": float(values.min()), "max": float(values.max()),
            "fraction_eq_0": float(np.mean(values == 0)), "fraction_eq_1": float(np.mean(values == 1)),
            "fraction_le_0.01": float(np.mean(values <= .01)), "fraction_ge_0.99": float(np.mean(values >= .99))}


def compose_slab(frame_slab, family):
    """``text3d_image_only_run.save_generation``'s composition on the slab, unchanged."""
    valid = family.coverage[family.zs].astype(bool)
    source, weight = family.source[family.zs], family.weight[family.zs]
    changed = weight * frame_slab + (1 - weight) * source
    return np.where(valid & family.field[family.zs], changed, source).astype(np.float32)


def preserve_check(composed_slab, family):
    """Max |composed - source| where weight == 0 inside U (mechanical preservation)."""
    keep = (family.weight[family.zs] == 0) & family.coverage[family.zs]
    return float(np.max(np.abs(composed_slab - family.source[family.zs])[keep])) if keep.any() else None


# ------------------------------------------------------------------------------------- TRAIN_OBSERVED SDF ----

def crop_equal(a, b):
    if any(a[key] != b[key] for key in ("crop_mm", "out_px", "pixel_mm")):
        return False
    if not np.array_equal(a["covered_yx"], b["covered_yx"]):
        return False
    return all(x["start"] == y["start"] and all(np.array_equal(x[key], y[key]) for key in ("voxel", "valid", "nearest"))
               for x, y in zip(a["axes"], b["axes"]))


def train_condition(arrays, anchor, family, cfg):
    """TRAIN_OBSERVED SDF from the training function and anchor, on the fixed parent family slab.

    Returns ``(latent [L,1,h,w] or None, R_train frame mask or None, record)``. A crop that
    differs from the family crop stops the comparison instead of resampling the SDF. The
    family's F, weight, source, crop and Z extent are never changed by this condition.
    """
    from .text3d_gpu_data import _training_sdf

    g = cfg["geometry"]
    crop = make_crop_map(arrays["pre_foreground"], crop_mm=g["crop_mm"], out_px=g["out_px"])
    latent, spatial = _training_sdf(arrays, anchor, crop, cfg)
    record = {"spatial": spatial, "anchor_status": anchor.get("status"),
              "anchor_provisional": anchor.get("status") != "PLACED",
              "crop_equal_to_family": crop_equal(crop, family.crop), "condition": "TRAIN_OBSERVED",
              "scope": "TRAIN diagnostic with post-operative information; not PRE-only"}
    if not record["crop_equal_to_family"]:
        return None, None, dict(record, status="CROP_MISMATCH_STOP")
    if not spatial.get("spatial_available"):
        return latent[family.zs].astype(np.float32), None, dict(record, status="MISSING_PRIMARY_POINT_ZERO_SENTINEL")
    core, support = SC.core_of(arrays), SC.brain_support(arrays)
    affine, spacing = np.asarray(arrays["frame_affine"], float), SC.spacing_of(arrays)
    delta = np.asarray(anchor["proposed_primary_centre_ras_mm"], float) - np.asarray(centroid_ras(core, affine))
    pad = int(np.ceil(g["margin_mm"] / min(spacing))) + 2
    padded_affine = affine.copy()
    padded_affine[:3, 3] -= affine[:3, :3] @ np.full(3, pad)
    shifted, _ = translate_template(SC.dilate_mm(np.pad(core, pad), spacing, g["margin_mm"]), padded_affine,
                                    delta, q=1.)
    region = shifted[tuple(slice(pad, pad + size) for size in core.shape)] & support
    rebuilt = SC.latent_sdf(SC.signed_distance(region, spacing, g["sdf_clip_mm"]), crop,
                            slice(0, core.shape[0]), g["cell"])
    if not np.array_equal(rebuilt, latent):
        return None, None, dict(record, status="R_TRAIN_REBUILD_MISMATCH_STOP")
    n = int(region.sum())
    zs = family.zs
    outside_z = int(region[:zs.start].sum() + region[zs.stop:].sum())
    in_F = int((region & family.field).sum())
    in_U = int((region & family.coverage).sum())
    record.update(R_train_voxels=n, R_train_ml=_ml(n, family.spacing), R_train_in_F=in_F,
                  R_train_outside_F=n - in_F, R_train_outside_F_fraction=_ratio(n - in_F, n),
                  R_train_outside_U=n - in_U, R_train_outside_family_Z=outside_z,
                  R_train_in_weight1=int((region & (family.weight >= 1)).sum()),
                  status="R_TRAIN_INSIDE_F" if n == in_F and not outside_z else "R_TRAIN_PARTLY_OUTSIDE_F_LIMITATION")
    return latent[zs].astype(np.float32), region, record


def sdf_difference(observed, deployed, family, regions, cell=8, tolerance=1e-6):
    """Cells where TRAIN_OBSERVED and DEPLOYED_ZERO SDF latents differ, and where they lie.

    ``regions`` are the full-frame regions of ``build_regions`` (not the slab views).
    """
    difference = np.abs(np.asarray(observed, np.float64) - np.asarray(deployed, np.float64))[:, 0]
    differ = difference > tolerance
    core_cells = blocks(to_grid(regions["core"], family), cell, "any")
    g_cells = blocks(to_grid(regions["G"], family), cell, "any") & ~core_cells
    return {"tolerance": tolerance, "cells": int(differ.size), "differing_cells": int(differ.sum()),
            "differing_fraction": float(differ.mean()), "l1_mean": float(difference.mean()),
            "linf": float(difference.max()), "differing_touching_core": int((differ & core_cells).sum()),
            "differing_touching_G_not_core": int((differ & g_cells).sum()),
            "differing_elsewhere": int((differ & ~core_cells & ~g_cells).sum()),
            "reading": "location/size of SDF differences; small fractions do not imply similar behaviour"}
