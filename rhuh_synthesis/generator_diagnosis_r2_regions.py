"""Fixed regions, slices, donors and cohort of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §4.2, §5, §8, §10.3).

CPU only. Every mask here comes from PRE inputs, the parent family, the POST validity masks
(support, foreground, finite) or the bundle anchors; never from a generated, decoded or scored
output. Arrays are ZYX. Latent masks are ``[L, h, w]`` on the family slab (``family.zs``); frame
masks are full-frame. Distances are physical millimetres; volumes are mL. NA keeps its reason.

Names follow the card: ``E`` edit cells (any F pixel of the 8x8 block), ``V`` cells whose whole
block is POST-valid, ``O = E & V`` (oracle cells), ``C / G_O / F_O`` the support-restricted
readouts, ``E_band`` (latent grid, primary for the anchor analysis) and ``F_band`` (1 mm frame,
secondary image readout). The two band sets are never merged under one name.
"""
import hashlib
import math

import numpy as np
from scipy import ndimage

from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC
from .representation import crop_forward, make_crop_map

BANDS = ("0-3mm", ">3-6mm", ">6-12mm", ">12mm")
_CROSS = ndimage.generate_binary_structure(3, 1)


def _ml(voxels, spacing):
    return float(voxels) * float(np.prod(spacing)) / 1000.0


def _ratio(numerator, denominator):
    return None if not denominator else float(numerator) / float(denominator)


def salted_hash(salt, *parts):
    """Hex SHA256 of ``salt + "|".join(parts)``; the card's fixed ranking key."""
    return hashlib.sha256((salt + "|".join(str(part) for part in parts)).encode("utf-8")).hexdigest()


def round_half_up(value):
    return math.floor(float(value) + 0.5)


# ------------------------------------------------------------------------------------------ latent cells ----

def latent_masks(case, cell=8):
    """``(E, V, O)`` on the family slab. ``O`` must equal the r1 oracle cells (``case.inserted``)."""
    family = case.family
    E = GR.edit_cells(family, cell)
    V = GR.blocks(GR.to_grid(case.post_valid, family), cell, "all")
    O = E & V
    if hasattr(case, "inserted") and not np.array_equal(O, case.inserted):
        raise ValueError(f"{case.alias}: E & V differs from the r1 oracle cells")
    return E, V, O


def common_valid(case):
    """Source and target support on the locked mapping: crop coverage, PRE support and POST validity."""
    family = case.family
    return family.coverage & family.support & case.post_valid


def restoration_regions(case, O, cell=8):
    """Full-frame C, G_O, F_O (card §5.2) plus G, outside-F and PRE core for the guards and readouts."""
    family = case.family
    support_O = GR.frame_support(O, family, cell)
    valid = common_valid(case)
    regions = {"C": case.full_regions["core"] & support_O & valid,
               "G_O": case.full_regions["G"] & support_O & valid,
               "F_O": case.full_regions["F"] & support_O & valid,
               "G": case.full_regions["G"],
               "outside_F": family.coverage & family.support & ~family.field}
    spacing = family.spacing
    intended = {"C": case.full_regions["core"], "G_O": case.full_regions["G"], "F_O": case.full_regions["F"]}
    record = {}
    for name, mask in regions.items():
        entry = {"voxels": int(mask.sum()), "ml": _ml(mask.sum(), spacing)}
        if name in intended:
            whole = int(intended[name].sum())
            entry.update(intended_voxels=whole, intended_ml=_ml(whole, spacing),
                         excluded_fraction=_ratio(whole - int(mask.sum()), whole),
                         status="" if mask.sum() >= GR.MIN_VOXELS else f"NA_UNDER_{GR.MIN_VOXELS}")
        record[name] = entry
    record["definitions"] = {
        "C": "PRE core & frame_support(O) & coverage & PRE support & POST validity",
        "G_O": "G & frame_support(O) & common_valid", "F_O": "F & frame_support(O) & common_valid",
        "G": "F & U & PRE support & fill weight 0 (parent initializer kept PRE)",
        "outside_F": "U & PRE support & ~F (composition preserves the source here)"}
    record["latent_cells"] = {"O": int(O.sum())}
    return regions, record


# -------------------------------------------------------------------------------------------------- bands ----

def distance_bands(mask, spacing, edges=(3.0, 6.0, 12.0)):
    """Band labels 1..4 inside ``mask`` by physical distance to the nearest boundary centre.

    Boundary: mask elements with at least one 6-neighbour outside the mask (the array border is
    outside). Distance: Euclidean, from each element centre to the nearest boundary centre, with
    ``spacing`` per axis. Labels: 1 = 0-3 mm, 2 = >3-6, 3 = >6-12, 4 = >12; 0 outside the mask.
    """
    mask = np.asarray(mask, bool)
    labels = np.zeros(mask.shape, np.uint8)
    if not mask.any():
        return labels, {"elements": 0, "boundary": 0, "spacing_mm": [float(s) for s in spacing]}
    interior = ndimage.binary_erosion(mask, structure=_CROSS, border_value=0)
    boundary = mask & ~interior
    distance = ndimage.distance_transform_edt(~boundary, sampling=[float(s) for s in spacing])
    labels[mask] = 1 + np.digitize(distance[mask], np.asarray(edges, float), right=True)
    counts = {name: int((labels == value).sum()) for value, name in enumerate(BANDS, start=1)}
    return labels, {"elements": int(mask.sum()), "boundary": int(boundary.sum()), "counts": counts,
                    "spacing_mm": [float(s) for s in spacing], "edges_mm": list(map(float, edges)),
                    "rule": "6-neighbour boundary; Euclidean distance between element centres"}


def latent_spacing(family, cell=8):
    """Physical spacing of the latent grid ``[Z, h, w]``: slice spacing and ``cell`` crop pixels in-plane."""
    pixel = float(family.crop["pixel_mm"])
    return (float(family.spacing[0]), cell * pixel, cell * pixel)


def _axis_cells(axis, cell):
    """Per frame index along one crop axis: nearest-pixel cell, and min/max cell over its covering pixels."""
    size = len(axis["nearest"])
    nearest = np.where(axis["nearest"] >= 0, axis["nearest"] // cell, -1)
    low, high = np.full(size, -1), np.full(size, -1)
    for pixel in np.flatnonzero(axis["valid"]):
        voxel, index = int(axis["voxel"][pixel]), pixel // cell
        if 0 <= voxel < size:
            low[voxel] = index if low[voxel] < 0 else min(low[voxel], index)
            high[voxel] = max(high[voxel], index)
    return nearest, low, high


def cells_to_frame(cell_labels, family, cell=8):
    """Latent-cell labels ``[L, h, w]`` -> frame labels by the nearest crop pixel; plus ambiguity counts.

    A voxel is ambiguous when the crop pixels inside it span cells with another label than the
    nearest one (rasterization of the 3 mm cells on the 1 mm frame).
    """
    labels = np.zeros(family.core.shape, np.uint8)
    (ay, ax) = family.crop["axes"]
    ny, ly, hy = _axis_cells(ay, cell)
    nx, lx, hx = _axis_cells(ax, cell)
    rows, cols = np.flatnonzero(ny >= 0), np.flatnonzero(nx >= 0)
    slab = np.asarray(cell_labels)
    assigned = slab[:, ny[rows]][:, :, nx[cols]]
    labels[family.zs][:, rows[:, None], cols[None, :]] = assigned
    ambiguous = np.zeros(assigned.shape, bool)
    for y_index in (ly[rows], hy[rows]):
        for x_index in (lx[cols], hx[cols]):
            other = slab[:, y_index][:, :, x_index]
            ambiguous |= other != assigned
    ambiguous &= assigned > 0
    return labels, {"ambiguous_voxels": int(ambiguous.sum()), "labelled_voxels": int((assigned > 0).sum()),
                    "rule": "nearest crop pixel -> its 8x8 cell; ambiguous = covering pixels span another label"}


def band_regions(case, E, O, edges, cell=8):
    """E_band (latent, primary) and F_band (frame, secondary) masks with their records.

    Returns ``(latent_bands [L,h,w] uint8, frame_rois {name: full-frame mask}, record)``. Frame ROIs
    are restricted like C: ``frame_support(O) & common_valid``. E-band frame ROIs carry the prefix
    ``Eband_`` and F-band ROIs ``Fband_``.
    """
    family = case.family
    latent, e_record = distance_bands(E, latent_spacing(family, cell), edges)
    e_frame, mapping = cells_to_frame(latent, family, cell)
    f_labels, f_record = distance_bands(family.field, family.spacing, edges)
    keep = GR.frame_support(O, family, cell) & common_valid(case)
    rois = {}
    for value, name in enumerate(BANDS, start=1):
        rois["Eband_" + name] = (e_frame == value) & keep
        rois["Fband_" + name] = (f_labels == value) & keep & family.field
    record = {"E_band": e_record, "E_band_frame_mapping": mapping, "F_band": f_record,
              "frame_rois": {name: int(mask.sum()) for name, mask in rois.items()},
              "primary": "E_band (latent grid) for the anchor analysis; F_band is the secondary image readout",
              "frame_restriction": "frame_support(O) & common_valid, as C"}
    return latent, rois, record


# ----------------------------------------------------------------------------------------- P1 slice list ----

def p1_slices(case, latent_bands, *, quantiles, limit, band_mm, edges, salt):
    """At most ``limit`` global z of the slab, fixed from inputs before any output (card §8.1).

    Four lists (z with PRE core; with G; with an E cell within ``band_mm`` of the E boundary; with
    PRE anatomy but no core), each read at the given quantiles with ``round_half_up(q (n - 1))``.
    Unique z keep their first reason; a short list is filled from the remaining anatomy z ranked by
    ``salted_hash(salt, alias, z)``. Returns ``(sorted z, record)``.
    """
    family = case.family
    zs, start = family.zs, family.start
    regions = case.full_regions
    core = regions["core"][zs].any(axis=(1, 2))
    g = regions["G"][zs].any(axis=(1, 2))
    near = np.zeros(len(core), bool)
    for value, upper in enumerate(edges, start=1):
        if upper <= band_mm:
            near |= (latent_bands == value).any(axis=(1, 2))
    anatomy = (family.support & family.coverage)[zs].any(axis=(1, 2))
    lists = {"core": core, "G": g, f"E_band_le_{band_mm:g}mm": near, "anatomy_no_core": anatomy & ~core}
    chosen, reasons = [], {}
    for name, flags in lists.items():
        values = [start + int(i) for i in np.flatnonzero(flags)]
        for q in quantiles:
            if not values:
                continue
            z = values[round_half_up(q * (len(values) - 1))]
            if z not in reasons:
                chosen.append(z)
                reasons[z] = f"{name}@q{q:g}"
    extra = [start + int(i) for i in np.flatnonzero(anatomy) if start + int(i) not in reasons]
    extra.sort(key=lambda z: salted_hash(salt, case.alias, z))
    for z in extra:
        if len(chosen) >= limit:
            break
        chosen.append(z)
        reasons[z] = "hash_fill"
    chosen = chosen[:limit]
    record = {"z": sorted(chosen), "reasons": {str(z): reasons[z] for z in sorted(chosen)},
              "list_sizes": {name: int(flags.sum()) for name, flags in lists.items()},
              "count": len(chosen), "limit": limit,
              "rule": "quantiles of the z lists, round half up; fill by salted hash; inputs only"}
    return sorted(chosen), record


# ------------------------------------------------------------------------------------------------ F_small ----

def field_small(case, *, margin_mm, cell=8):
    """F_small = F & [dilate_mm(K | R_zero, margin) | fill footprint] from PRE/source inputs (card §10.3).

    Returns ``(F_small frame mask, E_small [L,h,w], record)``. The family's F, weight, source, crop,
    Z extent and SDF stay unchanged; only the sampler's edit cells change.
    """
    family = case.family
    K, R_zero = family.core, family.conditions["zero"].R_valid
    footprint = case.fill_weight > 0
    small = family.field & (SC.dilate_mm(K | R_zero, family.spacing, margin_mm) | footprint)
    E = GR.edit_cells(family, cell)
    E_small = GR.blocks(GR.to_grid(small, family), cell, "any")
    if (E_small & ~E).any():
        raise ValueError(f"{case.alias}: E_small leaves the parent edit cells")
    spacing = family.spacing
    kept = _ratio(E_small.sum(), E.sum())
    record = {"F_voxels": int(family.field.sum()), "F_small_voxels": int(small.sum()),
              "F_small_ml": _ml(small.sum(), spacing), "F_ml": _ml(family.field.sum(), spacing),
              "F_small_over_F_voxels": _ratio(small.sum(), family.field.sum()),
              "E_cells": int(E.sum()), "E_small_cells": int(E_small.sum()), "E_small_over_E_cells": kept,
              "freed_cells": int((E & ~E_small).sum()),
              "distinct": "NO_DISTINCT_FIELD_INTERVENTION" if kept is not None and kept > 0.95 else "DISTINCT",
              "margin_mm": float(margin_mm),
              "rule": "F & [dilate_mm(K | R_zero, margin) | fill_weight > 0]; PRE/source inputs only"}
    return small, E_small, record


def condition_support(R_train, F_small, E_small, family, cell=8, threshold=0.05):
    """p_F and p_E of R_train (supported, before clipping to the edit) outside the small field (card §10.3)."""
    if R_train is None:
        return {"status": "NA", "na_reason": "R_train unavailable (missing primary point or stop)",
                "p_F": None, "p_E": None}
    R_train = np.asarray(R_train, bool)
    n = int(R_train.sum())
    if not n:
        return {"status": "NA", "na_reason": "empty R_train", "p_F": None, "p_E": None}
    support_E = GR.frame_support(E_small, family, cell)
    out_F, out_E = int((R_train & ~F_small).sum()), int((R_train & ~support_E).sum())
    p_F, p_E = out_F / n, out_E / n
    worst = max(p_F, p_E)
    status = ("CONDITION_OUTSIDE_EDIT" if worst > threshold else
              "LIMITED_CONDITION_SUPPORT" if worst > 0 else "FULL_CONDITION_SUPPORT")
    spacing = family.spacing
    return {"status": status, "p_F": p_F, "p_E": p_E, "threshold_inclusive": threshold,
            "R_train_voxels": n, "R_train_ml": _ml(n, spacing), "outside_F_small_ml": _ml(out_F, spacing),
            "outside_E_small_ml": _ml(out_E, spacing),
            "denominator": "R_train supported (R_raw & PRE support) before clipping to the edit region"}


# ------------------------------------------------------------------------------------------------- donors ----

def choose_donor(query, pool, salt):
    """One donor per query: the smallest ``salted_hash(salt, query, donor)`` over the pool minus the query."""
    candidates = sorted(alias for alias in pool if alias != query)
    if not candidates:
        raise ValueError("No donor candidate")
    ranked = sorted(candidates, key=lambda alias: salted_hash(salt, query, alias))
    return ranked[0], {"query": query, "donor": ranked[0], "pool_size": len(candidates),
                       "rule": "adaptation cases minus the query, smallest salted SHA256",
                       "hash": salted_hash(salt, query, ranked[0])}


def plane_superior(affine, slices):
    """Superior RAS coordinate of axial planes 0..slices-1; None unless axis-aligned with +S along z."""
    affine = np.asarray(affine, float)
    linear = affine[:3, :3]
    if (not np.isfinite(affine).all() or not np.allclose(linear, np.diag(np.diag(linear)), atol=1e-7)
            or linear[2, 2] <= 0):
        return None
    return affine[2, 2] * np.arange(slices, dtype=float) + affine[2, 3]


def map_planes(query_z, query_arrays, donor_arrays):
    """Donor plane per query plane by relative superior position inside each PRE-support S extent.

    ``u = (S_q - S_q_min) / (S_q_max - S_q_min)`` is not clamped; the donor plane is the supported
    donor plane nearest to ``S_d_min + u (S_d_max - S_d_min)``, ties to the smaller z. Degenerate
    extents or orientations give NA rows (no implicit resampling).
    """
    rows = []
    q_support = np.asarray(query_arrays["pre_foreground"], bool).any(axis=(1, 2))
    d_support = np.asarray(donor_arrays["pre_foreground"], bool).any(axis=(1, 2))
    q_s = plane_superior(query_arrays["frame_affine"], len(q_support))
    d_s = plane_superior(donor_arrays["frame_affine"], len(d_support))
    reason = ("orientation_not_axis_aligned_superior" if q_s is None or d_s is None else
              "no_supported_plane" if not q_support.any() or not d_support.any() else "")
    if not reason:
        q_min, q_max = q_s[q_support].min(), q_s[q_support].max()
        d_min, d_max = d_s[d_support].min(), d_s[d_support].max()
        if q_max <= q_min or d_max <= d_min:
            reason = "degenerate_support_extent"
    for z in query_z:
        if reason:
            rows.append({"query_z": int(z), "donor_z": None, "status": "NA", "na_reason": reason})
            continue
        u = (q_s[z] - q_min) / (q_max - q_min)
        target = d_min + u * (d_max - d_min)
        planes = np.flatnonzero(d_support)
        distance = np.abs(d_s[planes] - target)
        best = planes[distance == distance.min()].min()
        rows.append({"query_z": int(z), "donor_z": int(best), "status": "OK", "u": float(u),
                     "query_S_mm": float(q_s[z]), "target_S_mm": float(target), "donor_S_mm": float(d_s[best]),
                     "mapping_error_mm": float(abs(d_s[best] - target)), "u_outside_0_1": bool(u < 0 or u > 1)})
    return rows


def donor_inputs(donor_arrays, donor_z, crop_cfg, encode, *, cell=8):
    """Donor PRE image latent and PRE label fractions on the donor's own PRE crop, plane by plane.

    ``encode(grid [N, H, W] in [0, 1]) -> scaled VAE mean [N, 4, h, w]`` is the sampler's PRE encoder.
    Planes without a donor (NA) are refused by the caller before this point.
    """
    import torch

    from .model import mask_fractions
    from .working_grid import crop_image

    crop = make_crop_map(donor_arrays["pre_foreground"], crop_mm=crop_cfg["crop_mm"], out_px=crop_cfg["out_px"])
    planes = np.asarray(donor_z, int)
    grid = np.clip(crop_image(np.asarray(donor_arrays["pre_image"], np.float32)[planes], crop), 0, 1)
    labels = crop_forward(np.asarray(donor_arrays["pre_label"])[planes], crop).astype(np.uint8)
    z_pre = encode(grid)
    m_pre = mask_fractions(labels, cell=cell)
    if not (torch.isfinite(z_pre).all() and torch.isfinite(m_pre).all()):
        raise FloatingPointError("Non-finite donor PRE inputs")
    record = {"crop_starts_yx": [float(axis["start"]) for axis in crop["axes"]],
              "excluded_foreground_voxels": int(crop["excluded_foreground_voxels"]),
              "rule": "donor's own PRE crop (make_crop_map of its PRE support); bilinear image, nearest labels"}
    return z_pre, m_pre, record


# ------------------------------------------------------------------------------------------------- cohort ----

def confirmation_cohort(aliases, anchors, flags, eligible, *, pilots, salt, per_group, total, minimum):
    """Up to ``total`` confirmation cases, 3 rET+ / 3 rET- by salted hash, never a pilot (card §4.2).

    ``eligible(alias) -> (bool, reason, details)`` is evaluated lazily in ranked order (input metadata
    and geometry only). A short group is filled from the other one. Fewer than ``minimum`` eligible
    cases gives ``INSUFFICIENT_CASES``. Returns the locked record; adaptation = all - confirmation.
    """
    rows, evaluated = {}, {}
    ranked = {1: [], 0: []}
    for alias in sorted(aliases):
        anchor = anchors.get(alias, {})
        point = anchor.get("proposed_primary_centre_ras_mm")
        finite = point is not None and np.isfinite(np.asarray(point, float)).all()
        row = {"alias": alias, "flag": int(flags[alias]), "anchor_status": anchor.get("status"),
               "finite_point": bool(finite), "hash": salted_hash(salt, alias), "pilot": alias in pilots,
               "evaluated": False, "eligible": False, "reason": ""}
        if alias in pilots:
            row["reason"] = "pilot_never_confirmation"
        elif anchor.get("status") != "PLACED":
            row["reason"] = f"anchor_{anchor.get('status')}"
        elif not finite:
            row["reason"] = "no_finite_primary_point"
        else:
            ranked[int(flags[alias])].append(alias)
            row["reason"] = "candidate"
        rows[alias] = row
    for members in ranked.values():
        members.sort(key=lambda alias: rows[alias]["hash"])

    def take(flag, wanted, chosen):
        for alias in ranked[flag]:
            if len([a for a in chosen if rows[a]["flag"] == flag]) >= wanted or len(chosen) >= total:
                break
            if alias in chosen:
                continue
            if alias not in evaluated:
                ok, reason, details = eligible(alias)
                evaluated[alias] = ok
                rows[alias].update(evaluated=True, eligible=bool(ok), reason=reason, details=details)
            if evaluated[alias]:
                chosen.append(alias)
        return chosen

    chosen = []
    for flag in (1, 0):
        take(flag, per_group, chosen)
    for flag in (1, 0):
        take(flag, total, chosen)
    chosen = chosen[:total]
    groups = {str(flag): sum(rows[a]["flag"] == flag for a in chosen) for flag in (1, 0)}
    status = ("INSUFFICIENT_CASES" if len(chosen) < minimum else
              "BALANCED" if groups["1"] == groups["0"] == per_group else "UNBALANCED_FILLED")
    adaptation = sorted(alias for alias in aliases if alias not in chosen)
    return {"confirmation": sorted(chosen), "selection_order": chosen, "adaptation": adaptation,
            "n_confirmation": len(chosen), "n_adaptation": len(adaptation), "groups": groups,
            "status": status, "rows": [rows[a] for a in sorted(rows)], "salt": salt,
            "rule": "PLACED + finite point + readable geometry + C >= min voxels; 3+3 by salted hash; "
                    "short group filled from the other; pilots never selected",
            "scope": "held out of every r2 update, donor pool and new fit; K1/I12 already saw all 24 TRAIN cases"}


def eligibility(case, cell=8):
    """``(ok, reason, details)`` of a built case for confirmation: C must hold >= MIN_VOXELS."""
    if case.train_sdf is None or case.R_train is None:
        return False, "train_observed_unavailable:" + str(case.train_status), {}
    _E, _V, O = latent_masks(case, cell)
    regions, record = restoration_regions(case, O, cell)
    n = int(regions["C"].sum())
    details = {"C_voxels": n, "C_ml": record["C"]["ml"], "O_cells": int(O.sum())}
    if n < GR.MIN_VOXELS:
        return False, f"C_under_{GR.MIN_VOXELS}", details
    return True, "eligible", details
