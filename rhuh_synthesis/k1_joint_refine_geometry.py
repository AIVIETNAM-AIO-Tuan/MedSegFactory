"""EXP-2026-020 rev 2 (card ``experiments/registry/EXP-2026-020.md``): Track D geometry on the 1-mm frame, CPU only.

- ``oracle_train_scaffold``: W = {p >= 0.5} of K1's soft cavity ``p``. The frame is cut into 8 x 8 x 8 mm cells from
  its origin (index 0 on every axis); a cell is cavity when it holds at least one W voxel (ANY pooling, C20-R2-01;
  cells cut by the far frame edges hold only their voxels inside the frame). The cells upsampled to 1 mm (nearest)
  are K_oracle. The scaffold mask is ID 1 on K_oracle and 0 elsewhere: r2's mask C, no ID 2 and no ID 3.
  U = K_oracle dilated 3 mm inside the PRE foreground, r2's U_C rule (``distance_transform_edt(~K) <= 3 mm``,
  K included): K1's generation region. TRAIN only: W comes from the real post-op scan, an oracle input.
- ``refiner_support``: S = the cells (same grid, ANY pooling) holding at least one voxel of W ∪ POST ID 2 ∪ POST ID 3,
  upsampled to 1 mm, then dilated 3 mm. S carries the coarse (cell-level) locations of the POST classes: an oracle
  hint that exists for TRAIN only. ``edit_region``: F = S ∩ valid with valid = PRE foreground ∩ POST support (the
  pilot's; POST support exists for TRAIN only). F does not depend on U.
- ``alpha_map``: alpha = min(1, d / 3 mm) inside F, d the distance in mm to the nearest voxel outside F computed on
  the whole frame (the space beyond the frame counts as outside F; the patch edge is not an F boundary, the patch is
  only a window cut afterwards); alpha = 0 outside F; the core is alpha = 1.
- ``reference_components``: the 26-connected ID 3 components of a patch, complete when the whole frame component
  lies inside the patch, and the positive case's eligibility (card "Điều kiện đủ của ca dương").
- ``cavity_rim``: the cavity guard's regions (C20-R2-04).
- ``input_audit``: what the scaffold and the refiner's conditions carry.

Shells and rims are {inner < d <= outer} in mm (the 1-mm inner gap leaves out the face neighbours at d = 1).
Arrays are [Z, Y, X] on the 1-mm frame; distances are in mm. Nothing here names a patient.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage

FULL = np.ones((3, 3, 3), bool)
CAVITY_ID, OEDEMA_ID, RET_ID = 1, 2, 3
EPS = 1e-9


def check_unit_spacing(spacing):
    """The frame spacing as three floats; refuses anything but 1 mm (cells are whole voxels)."""
    values = np.asarray(spacing, float)
    if values.shape != (3,) or not np.isfinite(values).all() or not np.allclose(values, 1.0, atol=1e-6):
        raise ValueError("Track D needs the 1-mm frame")
    return (1.0, 1.0, 1.0)


def arrays_sha256(arrays):
    """SHA-256 over names, dtypes, shapes and bytes of a dict of arrays in name order (``skeleton_geometry`` rule)."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def array_sha256(*arrays):
    """SHA-256 over dtype, shape and bytes (``z_consistency.array_sha256``): the pilot reference arrays' rule."""
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(np.asarray(array))
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _volume(value, name, dtype=None):
    array = np.asarray(value) if dtype is None else np.asarray(value, dtype)
    if array.ndim != 3 or not array.size:
        raise ValueError(f"{name} must be a nonempty [Z, Y, X] volume")
    return array


def _cell(cell_mm):
    cell = round(float(cell_mm))
    if cell != float(cell_mm) or cell < 1:
        raise ValueError("cell_mm must be a whole positive number of 1-mm voxels")
    return cell


def _blocks(array, cell):
    z, y, x = array.shape
    return array.reshape(z // cell, cell, y // cell, cell, x // cell, cell).sum(axis=(1, 3, 5))


def _padded_counts(mask, cell):
    padded = tuple(-(-n // cell) * cell for n in mask.shape)
    pad = [(0, p - n) for p, n in zip(padded, mask.shape)]
    return _blocks(np.pad(mask.astype(np.int64), pad), cell), _blocks(np.pad(np.ones(mask.shape, np.int64), pad), cell)


def _upsample(cells, cell, shape):
    up = np.repeat(np.repeat(np.repeat(cells, cell, axis=0), cell, axis=1), cell, axis=2)
    return np.ascontiguousarray(up[: shape[0], : shape[1], : shape[2]])


def cell_any(mask, cell=8):
    """``(cells [nz, ny, nx] bool, upsampled [Z, Y, X] bool, counts)``: a cell is True when it holds at least one
    voxel of ``mask`` (ANY pooling; a cell cut by the far frame edges counts its voxels inside the frame, the padding
    adds none); the cells are repeated to voxels (nearest upsampling) and cut to the frame."""
    mask = _volume(mask, "mask").astype(bool)
    cell = _cell(cell)
    counts, _ = _padded_counts(mask, cell)
    cells = counts > 0
    return cells, _upsample(cells, cell, mask.shape), counts


def blockwise_constant(mask, cell=8):
    """True when ``mask`` takes one value on every cell of the frame grid (no detail finer than a cell)."""
    mask = _volume(mask, "mask").astype(bool)
    ones, sizes = _padded_counts(mask, _cell(cell))
    return bool(((ones == 0) | (ones == sizes)).all())


def dilate_within(mask, mm, spacing):
    """Voxels within ``mm`` of ``mask`` (``mask`` included), r2's U_C distance rule; empty for an empty mask."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return np.zeros(mask.shape, bool)
    return ndimage.distance_transform_edt(~mask, sampling=spacing) <= float(mm) + EPS


def oracle_train_scaffold(p, pre_foreground, spacing, *, cell_mm=8.0, threshold=0.5, u_dilate_mm=3.0):
    """``(arrays, record)`` of the oracle TRAIN scaffold on the whole frame: W, the cells, K_oracle, the scaffold mask
    (uint8, ID 1 on K_oracle) and U = K_oracle dilated ``u_dilate_mm`` inside the PRE foreground."""
    spacing = check_unit_spacing(spacing)
    p = _volume(p, "p", np.float32)
    foreground = _volume(pre_foreground, "pre_foreground").astype(bool)
    if p.shape != foreground.shape:
        raise ValueError("p and the PRE foreground must share the frame")
    if not np.isfinite(p).all() or float(p.min()) < 0.0 or float(p.max()) > 1.0:
        raise ValueError("p must be finite in [0, 1]")
    cell = _cell(cell_mm)
    w = p >= float(threshold)
    cells, k, _ = cell_any(w, cell)
    u = dilate_within(k, u_dilate_mm, spacing) & foreground
    mask = k.astype(np.uint8) * np.uint8(CAVITY_ID)
    record = {"cell_mm": float(cell), "threshold": float(threshold), "pooling": "any", "u_dilate_mm": float(u_dilate_mm),
              "w_voxels": int(w.sum()), "cavity_cells": int(cells.sum()), "k_voxels": int(k.sum()),
              "k_voxels_outside_pre_foreground": int((k & ~foreground).sum()), "u_voxels": int(u.sum()),
              "w_voxels_outside_k": int((w & ~k).sum()), "k_voxels_outside_w": int((k & ~w).sum())}
    return {"W": w, "cells": cells, "K": k, "U": u, "mask": mask}, record


def refiner_support(w, post_label, spacing, *, cell_mm=8.0, dilate_mm=3.0):
    """``(S, record)`` on the whole frame: the cells holding at least one voxel of W ∪ POST ID 2 ∪ POST ID 3 (ANY
    pooling on the scaffold's grid), upsampled to 1 mm, dilated ``dilate_mm``. Oracle (TRAIN only): S carries the
    coarse locations of the POST classes, never their shape inside a cell."""
    spacing = check_unit_spacing(spacing)
    w = _volume(w, "W").astype(bool)
    label = _volume(post_label, "post_label")
    if label.shape != w.shape:
        raise ValueError("W and the POST label must share the frame")
    cell = _cell(cell_mm)
    id2, id3 = label == OEDEMA_ID, label == RET_ID
    cells, up, _ = cell_any(w | id2 | id3, cell)
    w_cells = cell_any(w, cell)[0]
    s = dilate_within(up, dilate_mm, spacing)
    record = {"cell_mm": float(cell), "pooling": "any", "dilate_mm": float(dilate_mm),
              "source": "cells of W ∪ POST ID 2 ∪ POST ID 3, upsampled, dilated",
              "oracle": "oracle input: S carries the coarse (cell-level) locations of the POST classes; TRAIN only",
              "source_voxels": {"W": int(w.sum()), "POST_ID2": int(id2.sum()), "POST_ID3": int(id3.sum())},
              "support_cells": int(cells.sum()), "support_cells_without_W": int((cells & ~w_cells).sum()),
              "upsampled_voxels": int(up.sum()), "s_voxels": int(s.sum()),
              "upsampled_blockwise_constant": blockwise_constant(up, cell)}
    return s, record


def edit_region(s_frame, pre_foreground, post_support):
    """F = S ∩ valid on the whole frame, valid = PRE foreground ∩ POST support."""
    s = _volume(s_frame, "S").astype(bool)
    fg, support = np.asarray(pre_foreground, bool), np.asarray(post_support, bool)
    if fg.shape != s.shape or support.shape != s.shape:
        raise ValueError("S, the PRE foreground and the POST support must share the frame")
    return s & fg & support


def alpha_map(edit, spacing, ramp_mm=3.0):
    """``(alpha float32, d float32 mm)`` on the grid of ``edit`` (the whole frame): alpha = min(1, d / ramp_mm) inside
    F and 0 outside, d the distance from an F voxel to the nearest voxel outside F. The space beyond the array counts
    as outside F (one-voxel False pad), so call this on the whole frame and cut the patch afterwards."""
    spacing = check_unit_spacing(spacing)
    edit = _volume(edit, "F").astype(bool)
    if float(ramp_mm) <= 0:
        raise ValueError("ramp_mm must be positive")
    padded = np.pad(edit, 1, constant_values=False)
    d = ndimage.distance_transform_edt(padded, sampling=spacing)[1:-1, 1:-1, 1:-1]
    alpha = np.where(edit, np.minimum(1.0, d / float(ramp_mm)), 0.0).astype(np.float32)
    return alpha, d.astype(np.float32)


def patch_slices(start, shape):
    """The frame slices of a patch ``start`` (Z, Y, X) of ``shape``."""
    start, shape = [int(v) for v in start], [int(v) for v in shape]
    if len(start) != 3 or len(shape) != 3 or min(start) < 0 or min(shape) < 1:
        raise ValueError("A patch needs a nonnegative 3D start and a positive 3D shape")
    return tuple(slice(s, s + n) for s, n in zip(start, shape))


def cut(frame_array, start, shape):
    """The patch of a frame array; refuses a patch that leaves the frame."""
    sl = patch_slices(start, shape)
    array = np.asarray(frame_array)
    if any(s.stop > n for s, n in zip(sl, array.shape)):
        raise ValueError("The patch leaves the frame")
    return array[sl]


def in_plane_thickness_mm(component):
    """2 x the largest per-slice 2D distance to the nearest voxel outside the component, minus 1 mm (the r2 analysis
    rule, ``piece_thickness.py``): the widest voxel-centred disc that fits in one axial slice."""
    component = _volume(component, "component").astype(bool)
    if not component.any():
        return None
    best = 0.0
    for z in np.flatnonzero(component.any(axis=(1, 2))):
        best = max(best, float(ndimage.distance_transform_edt(component[z]).max()))
    return 2.0 * best - 1.0


def bbox_mm(component, spacing):
    """3D bounding box extent of a component in mm (voxel extents included), Z, Y, X."""
    points = np.argwhere(np.asarray(component, bool))
    return [float(v) for v in (points.max(axis=0) - points.min(axis=0) + 1) * np.asarray(spacing, float)]


def shell_of(component, region, spacing, *, inner_mm=1.0, outer_mm=3.0):
    """Voxels of ``region`` at distance d from the component with inner_mm < d <= outer_mm (component excluded)."""
    component = np.asarray(component, bool)
    d = ndimage.distance_transform_edt(~component, sampling=spacing)
    return (d > float(inner_mm) + EPS) & (d <= float(outer_mm) + EPS) & ~component & np.asarray(region, bool)


def reference_components(label_patch, label_frame, start, alpha, valid, post, spacing, *, shell_mm=(1.0, 3.0),
                         min_shell_voxels=20, contrast_min=0.05):
    """``(rows, masks, shells)`` for the reference ID 3 of a patch: one row per 26-connected component of the patch.

    A component is complete when its whole frame component lies inside the patch. The shell is {1 < d <= 3 mm}
    around the component, on valid voxels the expert left at 0 (no lesion label; the export has no ignore label). It
    is eligible (card "Điều kiện đủ") when complete, entirely in the alpha = 1 core, with >= ``min_shell_voxels``
    shell voxels and a POST signed contrast (component mean minus shell mean, [0, 1] export scale) of magnitude
    >= ``contrast_min``. ``masks`` and ``shells`` are in row order: the fixed reference voxels of the image check."""
    spacing = check_unit_spacing(spacing)
    label_patch = _volume(label_patch, "label_patch")
    shape = label_patch.shape
    alpha = np.asarray(alpha, np.float32)
    valid = np.asarray(valid, bool)
    post = np.asarray(post, np.float64)
    if post.ndim == 4 and post.shape[0] == 1:
        post = post[0]
    if alpha.shape != shape or valid.shape != shape or post.shape != shape:
        raise ValueError("alpha, valid and post must have the patch shape")
    frame_labels, _ = ndimage.label(np.asarray(label_frame) == RET_ID, structure=FULL)
    frame_cut = cut(frame_labels, start, shape)
    if not np.array_equal(cut(np.asarray(label_frame), start, shape) == RET_ID, label_patch == RET_ID):
        raise ValueError("The patch labels differ from the frame labels at the patch")
    patch_labels, count = ndimage.label(label_patch == RET_ID, structure=FULL)
    background = valid & (label_patch == 0)
    rows, masks, shells = [], [], []
    for index in range(1, count + 1):
        component = patch_labels == index
        owners = np.unique(frame_cut[component])
        if len(owners) != 1 or owners[0] == 0:
            raise ValueError("A patch component must belong to one frame component")
        voxels = int(component.sum())
        complete = int((frame_labels == owners[0]).sum()) == voxels
        in_core = bool((alpha[component] >= 1.0).all())
        in_edit = float((alpha[component] > 0).mean())
        shell = shell_of(component, background, spacing, inner_mm=shell_mm[0], outer_mm=shell_mm[1])
        n_shell = int(shell.sum())
        contrast = float(post[component].mean() - post[shell].mean()) if n_shell else None
        thickness = in_plane_thickness_mm(component)
        box = bbox_mm(component, spacing)
        reasons = []
        if not complete:
            reasons.append("CUT_BY_PATCH")
        if in_edit < 1.0:
            reasons.append("OUTSIDE_F")
        elif not in_core:
            reasons.append("NOT_IN_ALPHA_CORE")
        if n_shell < int(min_shell_voxels):
            reasons.append("SHELL_UNDER_MIN")
        if contrast is None or abs(contrast) < float(contrast_min):
            reasons.append("POST_CONTRAST_UNDER_MIN")
        rows.append({"component": index, "voxels": voxels, "volume_mm3": voxels * float(np.prod(spacing)),
                     "bbox_zyx_mm": box, "in_plane_thickness_mm": thickness, "complete": complete,
                     "in_alpha_core": in_core, "fraction_in_F": in_edit, "min_alpha": float(alpha[component].min()),
                     "shell_voxels": n_shell, "post_contrast": contrast, "eligible": not reasons,
                     "not_eligible_because": reasons,
                     "group_bbox_in_plane_lt_3mm": bool(box[1] < 3.0 and box[2] < 3.0),
                     "group_in_plane_thickness_lt_3mm": bool(thickness is not None and thickness < 3.0)})
        masks.append(component)
        shells.append(shell)
    return rows, masks, shells


def positive_eligibility(rows):
    """The positive case is eligible when at least one reference component is (card "Điều kiện đủ của ca dương")."""
    eligible = [row["component"] for row in rows if row["eligible"]]
    return {"eligible": bool(eligible), "eligible_components": eligible,
            "not_checkable": [{"component": row["component"], "because": row["not_eligible_because"]}
                              for row in rows if not row["eligible"]]}


def cavity_rim(w_frame, valid_patch, label_patch, start, shape, spacing, *, inner_mm=1.0, rim_mm=3.0):
    """``(cavity, rim)`` of the cavity guard on the patch (C20-R2-04): cavity = W ∩ patch ∩ valid; rim = {inner_mm <
    d <= rim_mm} ∩ patch ∩ valid ∩ expert label 0, with d the distance to W in the whole frame (W beyond the patch
    counts, so a voxel next to W outside the patch is not rim)."""
    spacing = check_unit_spacing(spacing)
    w_frame = np.asarray(w_frame, bool)
    valid = np.asarray(valid_patch, bool)
    label = np.asarray(label_patch)
    if valid.shape != tuple(int(v) for v in shape) or label.shape != valid.shape:
        raise ValueError("valid and the label must have the patch shape")
    cavity = np.asarray(cut(w_frame, start, shape), bool) & valid
    if not w_frame.any():
        return cavity, np.zeros(valid.shape, bool)
    sl = patch_slices(start, shape)
    margin = int(np.ceil(rim_mm)) + 1  # every W voxel within rim_mm of the patch lies in this box
    box = tuple(slice(max(0, s.start - margin), min(n, s.stop + margin)) for s, n in zip(sl, w_frame.shape))
    local = w_frame[box]
    d = ndimage.distance_transform_edt(~local, sampling=spacing) if local.any() else np.full(local.shape, np.inf)
    d = d[tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip(sl, box))]
    rim = valid & (label == 0) & (d > float(inner_mm) + EPS) & (d <= float(rim_mm) + EPS)
    return cavity, rim


def input_audit(scaffold, support_record, label_frame, start, shape, post_support_patch, *, cell=8, u_dilate_mm=3.0,
                spacing=None, pre_foreground=None):
    """What the scaffold and the refiner's conditions carry (card: the scaffold holds no ID 3 and no POST detail
    under 8 mm; S is recorded as an oracle hint of the POST classes' coarse locations).

    - the scaffold mask's IDs are within {0, 1} and K_oracle is constant on every 8-mm cell;
    - W holds no voxel the expert labelled (p is 0 there), so the scaffold is built from no expert label;
    - U equals K_oracle dilated ``u_dilate_mm`` inside the PRE foreground (recomputed);
    - ``id3_cells_outside_scaffold``: cells that hold expert ID 3 but are not scaffold cells (descriptive: the ID 3
      location the scaffold does not carry);
    - S's source cells are constant on cells (``support_record``); the POST support fraction of the patch (valid = PRE
      foreground ∩ POST support; 1.0 means alpha carries no POST field-of-view boundary in this patch).
    """
    k, w, mask, u = (np.asarray(scaffold[name]) for name in ("K", "W", "mask", "U"))
    label = np.asarray(label_frame)
    ids = sorted(int(v) for v in np.unique(mask))
    id3_cells = cell_any(label == RET_ID, cell)[0]
    recomputed_u = None
    if spacing is not None and pre_foreground is not None:
        recomputed_u = bool(np.array_equal(dilate_within(k, u_dilate_mm, spacing) & np.asarray(pre_foreground, bool),
                                           u.astype(bool)))
    support = np.asarray(post_support_patch, bool)
    record = {"scaffold_ids": ids, "scaffold_ids_ok": set(ids) <= {0, CAVITY_ID},
              "k_blockwise_constant": blockwise_constant(k, cell), "u_recomputed_equal": recomputed_u,
              "w_voxels_on_expert_labels": int((w.astype(bool) & (label != 0)).sum()),
              "id3_cells_outside_scaffold": int((id3_cells & ~np.asarray(scaffold["cells"], bool)).sum()),
              "k_in_patch_voxels": int(cut(k, start, shape).sum()),
              "support_upsampled_blockwise_constant": bool(support_record["upsampled_blockwise_constant"]),
              "support_oracle_note": support_record["oracle"],
              "post_support_fraction_in_patch": float(support.mean()),
              "refiner_conditions": ["K1 base (PRE + scaffold + seed)", "PRE", "K_oracle", "alpha (from S, F)"],
              "refiner_never_gets": ["POST image", "expert ID 3 shape", "features of POST or ID 3"]}
    record["ok"] = bool(record["scaffold_ids_ok"] and record["k_blockwise_constant"]
                        and record["w_voxels_on_expert_labels"] == 0 and record["support_upsampled_blockwise_constant"]
                        and recomputed_u in (None, True))
    return record
