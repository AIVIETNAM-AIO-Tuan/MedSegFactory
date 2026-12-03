"""EXP-2026-014: intervention envelopes, the physical SDF, the shared edit field and the D0 audit (CPU, no model).

The card ``experiments/registry/EXP-2026-014.md`` holds the design; ``configs/experiments/EXP-2026-014.json`` the
frozen settings. Everything here works in the export's 1 mm frame (arrays ``[Z, Y, X]``, RAS ``frame_affine``).

- ``R`` is an intervention envelope, never cavity truth. Training: ``R_train = dilation(C_ref, m_R) & brain`` with
  ``C_ref = p_K1 >= 0.5`` (rule-derived weak reference). Inference: ``R_q = dilation(scale(K, q), m_R) & brain`` with
  ``K`` the pre-op core (IDs 1 and 3).
- ``brain`` is the export's ``pre_foreground``. The card's names ``pre_brain_support``, ``valid_pre_brain``,
  ``pre_support`` and ``pre_foreground`` are deliberate aliases of that one field (``brain_support``): a proxy support
  from the export, not an expert brain segmentation. The crop coverage (``crop["covered_yx"]``) is another field and is
  never mixed with it.
- ``SDF = clip(EDT(~R) - EDT(R), -10, 10) / 10`` with physical spacing: negative inside, never clamped to [0, 1], never
  through the VAE. It goes to the 512 grid by linear crop (+1 outside the frame) and to the 64 x 64 latent grid by the
  8 x 8 block mean.
- ``F = dilation(R_union, 10 mm) & brain``; the composition weight is ``clip(1 - d / 10 mm, 0, 1)`` (1 in ``R_union``),
  0 outside the brain support. One ``F``, weight, crop and slice extent per patient for every q, arm and flag.

Nothing here names a patient. Scenario envelopes are hypothetical conditions, not forecasts of the real outcome.
"""

import hashlib
import json
import math

import numpy as np
from scipy import ndimage

from .controls import frame_spacing
from .representation import crop_forward, make_crop_map

CORE_IDS = (1, 3)
CAVITY_ID, RET_ID = 1, 3
STRUCTURE_26 = np.ones((3, 3, 3), bool)
IMAGE_TEMPLATE = ("Postoperative contrast-enhanced T1-weighted brain MRI. Resection cavity. "
                  "Residual enhancing tumor in this volume: {status}.")
MASK_TEMPLATE = ("Segmentation task: cavity, peritumoral abnormality, residual enhancing tumor. "
                 "Residual enhancing tumor in this volume: {status}.")
STATUS = {0: "absent", 1: "present"}


class StopPipeline(RuntimeError):
    """A frozen stop rule fired (STOP_DATA_REVIEW, CROP_FIX_REQUIRED, ...); its ``code`` names the rule."""

    def __init__(self, code, message, record=None):
        super().__init__(f"{code}: {message}")
        self.code, self.record = code, record


# ---------------------------------------------------------------------------------------------- prompts ----

def global_prompts(flag):
    """``(image prompt, mask prompt)`` of one volume-level rET flag (0 absent, 1 present), the same on every slice."""
    status = STATUS[int(flag)]
    return IMAGE_TEMPLATE.format(status=status), MASK_TEMPLATE.format(status=status)


def prompt_record(tokenizer):
    """Token IDs, lengths and text hashes of the four prompts; raises if one would be truncated (CLIP's 77)."""
    out = {}
    limit = int(tokenizer.model_max_length)
    for flag in (0, 1):
        for stream, text in zip(("image", "mask"), global_prompts(flag)):
            ids = tokenizer(text, truncation=False).input_ids
            if len(ids) >= limit:
                raise StopPipeline("STOP_DATA_REVIEW", f"the {stream} prompt for flag {flag} has {len(ids)} tokens, "
                                                       f"the encoder keeps {limit}")
            out[f"{stream}_{STATUS[flag]}"] = {"tokens": len(ids), "ids": [int(i) for i in ids],
                                               "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    out["max_length"] = limit
    return out


# --------------------------------------------------------------------------------------------- supports ----

def brain_support(arrays):
    """The export's ``pre_foreground`` (the one brain-support field; see the module docstring), checked."""
    support = np.asarray(arrays["pre_foreground"])
    if support.dtype != bool or support.shape != np.asarray(arrays["pre_label"]).shape:
        raise ValueError("pre_foreground must be a boolean array with the pre-op label's shape")
    return support


def spacing_of(arrays):
    spacing = frame_spacing(arrays["frame_affine"])
    if not all(math.isfinite(s) and s > 0 for s in spacing):
        raise ValueError(f"Invalid frame spacing {spacing}")
    return spacing


def core_of(arrays):
    return np.isin(np.asarray(arrays["pre_label"]), CORE_IDS)


def train_flag(label_frame):
    """Volume-level rET flag of a training visit: 1 when the trusted post-op label holds at least one ID-3 voxel."""
    return int((np.asarray(label_frame) == RET_ID).any())


def _box(mask, margin, shape):
    index = np.argwhere(mask)
    low = np.maximum(index.min(axis=0) - margin, 0)
    high = np.minimum(index.max(axis=0) + margin + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high))


def distance_within(mask, spacing, radius_mm):
    """``EDT(~mask)`` in mm, exact up to ``radius_mm`` (computed in a box around the mask), ``inf`` beyond the box.

    Any voxel within ``radius_mm`` of the mask lies inside the box (margin ``ceil(radius / min spacing) + 2``), so
    thresholds up to ``radius_mm`` equal those of the full-frame transform.
    """
    mask = np.asarray(mask, bool)
    out = np.full(mask.shape, np.inf)
    if not mask.any():
        return out
    margin = int(math.ceil(float(radius_mm) / min(spacing))) + 2
    box = _box(mask, margin, mask.shape)
    out[box] = ndimage.distance_transform_edt(~mask[box], sampling=spacing)
    return out


def dilate_mm(mask, spacing, radius_mm):
    return distance_within(mask, spacing, radius_mm) <= float(radius_mm) + 1e-9


# ------------------------------------------------------------------------------------- training envelope ----

def margin_ladder(cases, spacing_of_case, ladder, min_coverage):
    """Train-only calibration of ``m_R`` (card 6.1): the smallest margin of the locked ladder with which every case has
    ``C_ref`` non-empty and at least ``min_coverage`` of ``C_ref`` and of the trusted rET target inside ``R``.

    ``cases``: ``{T label: {"c_ref", "ret", "support"}}`` (frame booleans). Empty rET skips the rET rule (empty GT).
    Returns ``{"margin_mm", "status", "per_case"}``; status ``STOP_DATA_REVIEW`` when a ``C_ref`` is empty or no margin
    works. Nothing is relabelled or dropped.
    """
    per_case = {}
    for label in sorted(cases):
        case = cases[label]
        per_case[label] = ladder_row(case["c_ref"], case["ret"], case["support"], spacing_of_case(label), ladder,
                                     min_coverage)
    return choose_margin(per_case, ladder)


def ladder_row(c_ref, ret, support, spacing, ladder, min_coverage):
    """One training case's row of ``margin_ladder``: volumes, voxels outside the support and, for every margin of the
    ladder, R's volume and the coverage of ``C_ref`` and of the rET target (None for an empty rET target)."""
    ladder = sorted(float(m) for m in ladder)
    c_ref, ret, support = (np.asarray(a, bool) for a in (c_ref, ret, support))
    voxel_ml = float(np.prod(spacing)) / 1000.0
    row = {"c_ref_ml": float(c_ref.sum()) * voxel_ml, "ret_ml": float(ret.sum()) * voxel_ml,
           "c_ref_outside_support_voxels": int((c_ref & ~support).sum()),
           "ret_outside_support_voxels": int((ret & ~support).sum()), "empty_c_ref": not c_ref.any(), "margins": {}}
    if row["empty_c_ref"]:
        return row
    distance = distance_within(c_ref, spacing, max(ladder))
    for m in ladder:
        r = (distance <= m + 1e-9) & support
        cov_c = float((c_ref & r).sum() / c_ref.sum())
        cov_r = None if not ret.any() else float((ret & r).sum() / ret.sum())
        row["margins"][str(m)] = {"r_ml": float(r.sum()) * voxel_ml, "coverage_c_ref": cov_c, "coverage_ret": cov_r,
                                  "pass": bool(cov_c >= min_coverage and (cov_r is None or cov_r >= min_coverage))}
    return row


def choose_margin(per_case, ladder):
    """The smallest margin of the ladder that every case passes; STOP_DATA_REVIEW on an empty ``C_ref`` or when none
    does (card 6.1)."""
    ladder = sorted(float(m) for m in ladder)
    empty = sorted(label for label, row in per_case.items() if row["empty_c_ref"])
    if empty:
        return {"margin_mm": None, "status": "STOP_DATA_REVIEW", "reason": f"empty C_ref in {empty}",
                "per_case": per_case, "ladder": ladder}
    for m in ladder:
        if all(per_case[label]["margins"][str(m)]["pass"] for label in per_case):
            return {"margin_mm": m, "status": "OK", "per_case": per_case, "ladder": ladder}
    return {"margin_mm": None, "status": "STOP_DATA_REVIEW", "reason": "no margin of the ladder covers every case",
            "per_case": per_case, "ladder": ladder}


def train_envelope(c_ref, support, spacing, margin_mm):
    return dilate_mm(c_ref, spacing, margin_mm) & np.asarray(support, bool)


# ------------------------------------------------------------------------------------ inference envelope ----

def components(mask, spacing):
    """26-connected components: count, volumes (ml, descending) and the largest one's share."""
    labels, count = ndimage.label(np.asarray(mask, bool), structure=STRUCTURE_26)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    sizes = np.sort(np.bincount(labels.ravel())[1:])[::-1] if count else np.zeros(0, int)
    total = int(sizes.sum())
    return {"count": int(count), "volumes_ml": [float(s) * voxel_ml for s in sizes],
            "main_share": float(sizes[0] / total) if total else None}


def scale_template(core, q, spacing, valid):
    """``S_q = scale(K, q)`` by inverse nearest neighbour around K's physical centroid with length factor ``q**(1/3)``.

    Built on a grid padded so that no part of ``S_q`` falls off the array; ``clip_fraction`` is
    ``Vol(S_q minus valid) / Vol(S_q)`` with the frame's exterior counted as invalid (card 6.2, before dilation).
    Returns ``(S_q padded, valid padded, pad_before, record)``. ``q = 1`` returns K itself.
    """
    core = np.asarray(core, bool)
    valid = np.asarray(valid, bool)
    spacing = np.asarray(spacing, float)
    if not core.any():
        raise ValueError("Empty pre-op core K")
    s = float(q) ** (1.0 / 3.0)
    index = np.argwhere(core)
    centre = index.mean(axis=0)  # voxel units; physical centroid / spacing (isotropic scaling in mm)
    low = np.floor(centre + (index.min(axis=0) - 0.5 - centre) * s).astype(int) - 1
    high = np.ceil(centre + (index.max(axis=0) + 0.5 - centre) * s).astype(int) + 1
    shape = np.asarray(core.shape)
    pad_before = np.maximum(-low, 0)
    pad_after = np.maximum(high - (shape - 1), 0)
    padded_shape = tuple(int(v) for v in shape + pad_before + pad_after)
    scaled = np.zeros(padded_shape, bool)
    grids = np.meshgrid(*(np.arange(lo, hi + 1) for lo, hi in zip(low, high)), indexing="ij")
    target = np.stack([g.ravel() for g in grids], axis=1)  # frame index coordinates of the box voxels
    source = np.floor(centre + (target - centre) / s + 0.5).astype(int)
    inside = np.all((source >= 0) & (source < shape), axis=1)
    hit = np.zeros(len(target), bool)
    hit[inside] = core[tuple(source[inside].T)]
    put = target[hit] + pad_before
    scaled[tuple(put.T)] = True
    valid_padded = np.zeros(padded_shape, bool)
    frame = tuple(slice(int(b), int(b) + int(n)) for b, n in zip(pad_before, shape))
    valid_padded[frame] = valid
    volume = int(scaled.sum())
    voxel_ml = float(np.prod(spacing)) / 1000.0
    k_parts, s_parts = components(core, spacing), components(scaled, spacing)
    record = {
        "q": float(q), "length_factor": s, "k_ml": float(core.sum()) * voxel_ml, "template_ml": volume * voxel_ml,
        "achieved_volume_factor": volume / float(core.sum()),
        "clip_fraction": float((scaled & ~valid_padded).sum() / volume) if volume else None,
        "centroid_mm": [float(c) for c in ((np.argwhere(scaled).mean(axis=0) - pad_before) * spacing)] if volume
        else None,
        "k_components": k_parts, "template_components": s_parts,
        "topology_warning": bool(s_parts["count"] > k_parts["count"]),
    }
    return scaled, valid_padded, pad_before, record


def inference_envelope(arrays, q, margin_mm, *, max_clip):
    """``(R_q in the frame, record)``: ``dilation(scale(K, q), m_R) & brain`` and the card 6.2 statistics.

    ``record["valid"]`` is False when the template is empty or more than ``max_clip`` of it falls outside the valid
    brain support (before dilation). The dilation's own loss outside the support is reported only. A rise in the
    component count is a topology warning, never a rejection by itself.
    """
    spacing = spacing_of(arrays)
    support = brain_support(arrays)
    scaled, valid_padded, pad_before, record = scale_template(core_of(arrays), q, spacing, support)
    dilated = dilate_mm(scaled, spacing, margin_mm)
    frame = tuple(slice(int(b), int(b) + int(n)) for b, n in zip(pad_before, support.shape))
    envelope = dilated[frame] & support
    voxel_ml = float(np.prod(spacing)) / 1000.0
    record.update(
        margin_mm=float(margin_mm), envelope_ml=float(envelope.sum()) * voxel_ml,
        dilation_lost_fraction=float((dilated & ~valid_padded).sum() / dilated.sum()) if dilated.any() else None,
        envelope_components=components(envelope, spacing),
        envelope_centroid_mm=[float(c) for c in np.argwhere(envelope).mean(axis=0) * spacing] if envelope.any()
        else None)
    problems = []
    if not record["template_ml"]:
        problems.append("empty template")
    elif record["clip_fraction"] > max_clip:
        problems.append(f"{record['clip_fraction']:.3f} of the template lies outside the valid brain support "
                        f"(limit {max_clip})")
    if not envelope.any():
        problems.append("empty envelope")
    record["problems"], record["valid"] = problems, not problems
    return envelope, record


def sample_q(low, high, *, seed, count=1):
    """``count`` volume factors from ``Uniform[low, high]`` with a geometry seed of their own (written and tested
    only; no phase of round 1 calls it, card 6.2)."""
    rng = np.random.default_rng(int(seed))
    return [float(v) for v in rng.uniform(float(low), float(high), size=int(count))]


# --------------------------------------------------------------------------------------------------- SDF ----

def signed_distance(envelope, spacing, clip_mm=10.0):
    """``clip(EDT(~R) - EDT(R), -clip, clip) / clip`` in the frame (float32): negative inside, +1 from ``clip_mm``
    outside. Empty ``R`` gives +1 everywhere and full ``R`` -1 (no boundary). Computed in a box around ``R`` that is
    wide enough for every clipped value to be exact."""
    envelope = np.asarray(envelope, bool)
    out = np.ones(envelope.shape, np.float32)
    if not envelope.any():
        return out
    if envelope.all():
        return -out
    margin = int(math.ceil(float(clip_mm) / min(spacing))) + 2
    box = _box(envelope, margin, envelope.shape)
    part = envelope[box]
    if part.all():  # the box holds no outside voxel: the frame border cuts R; widen to the whole frame
        box, part = tuple(slice(0, n) for n in envelope.shape), envelope
    outside = ndimage.distance_transform_edt(~part, sampling=spacing)
    inside = ndimage.distance_transform_edt(part, sampling=spacing)
    out[box] = (np.clip(outside - inside, -clip_mm, clip_mm) / clip_mm).astype(np.float32)
    return out


def crop_field(volume_zyx, crop, *, cval):
    """``working_grid.crop_image`` with an explicit exterior value: linear sampling at the crop pixels' centres,
    ``cval`` where a centre lies outside the frame. Values are never clipped."""
    volume = np.asarray(volume_zyx, dtype=np.float32)
    (ay, ax) = crop["axes"]
    pixel = crop["pixel_mm"]
    matrix = np.diag([1.0, pixel, pixel])
    offset = [0.0, ay["start"] + 0.5 * pixel - 0.5, ax["start"] + 0.5 * pixel - 0.5]
    out_px = crop["out_px"]
    return ndimage.affine_transform(volume, matrix, offset=offset, output_shape=(volume.shape[0], out_px, out_px),
                                    order=1, mode="constant", cval=float(cval), prefilter=False).astype(np.float32)


def block_mean(grid, cell=8):
    """``[Z, H, W]`` -> ``[Z, H / cell, W / cell]`` by the mean of each ``cell x cell`` block."""
    grid = np.asarray(grid, np.float32)
    z, h, w = grid.shape
    if h % cell or w % cell:
        raise ValueError(f"H={h} and W={w} must be divisible by {cell}")
    return grid.reshape(z, h // cell, cell, w // cell, cell).mean(axis=(2, 4)).astype(np.float32)


def block_any(grid, cell=8):
    grid = np.asarray(grid, bool)
    z, h, w = grid.shape
    return grid.reshape(z, h // cell, cell, w // cell, cell).any(axis=(2, 4))


def latent_sdf(sdf_frame, crop, zs, cell=8):
    """The SDF on the latent grid of the slices ``zs`` (``[L, 1, h, w]`` float32): crop (+1 outside), block mean."""
    grid = crop_field(np.asarray(sdf_frame, np.float32)[zs], crop, cval=1.0)
    return block_mean(grid, cell)[:, None]


def negative_support(envelope, latent, crop, zs, cell=8):
    """Card 6.3: every 3D component of ``R`` (inside the slices ``zs``) must own at least one latent cell with a
    negative SDF among the cells its own pixels touch. Returns ``{"pass", "components", "profile"}``; ``profile`` gives,
    per slice, R's voxels, the latent cells R touches and how many of them are negative."""
    envelope = np.asarray(envelope, bool)[zs]
    latent = np.asarray(latent, np.float32)[:, 0]
    labels, count = ndimage.label(envelope, structure=STRUCTURE_26)
    comps = []
    for k in range(1, count + 1):
        part = labels == k
        slices = np.flatnonzero(part.any(axis=(1, 2)))
        cells = block_any(crop_forward(part[slices].astype(np.uint8), crop).astype(bool), cell)
        negative = int((cells & (latent[slices] < 0)).sum())
        comps.append({"voxels": int(part.sum()), "cells": int(cells.sum()), "negative_cells": negative,
                      "pass": negative > 0})
    grid = crop_forward(envelope.astype(np.uint8), crop).astype(bool)
    touched = block_any(grid, cell)
    profile = [{"slice": int(z), "voxels": int(envelope[z].sum()), "cells": int(touched[z].sum()),
                "negative_cells": int((touched[z] & (latent[z] < 0)).sum())} for z in range(len(envelope))
               if envelope[z].any()]
    return {"pass": bool(comps) and all(c["pass"] for c in comps), "components": comps, "profile": profile}


# ------------------------------------------------------------------------------------------ edit field ----

def edit_field(envelope_union, support, spacing, ramp_mm=10.0):
    """``(F, weight)``: ``F = dilation(R_union, ramp) & support``; weight 1 in ``R_union``, ``1 - d / ramp`` outside,
    0 from ``ramp_mm`` on and 0 outside the support (card 6.4)."""
    support = np.asarray(support, bool)
    distance = distance_within(envelope_union, spacing, ramp_mm)
    weight = np.where(support, np.clip(1.0 - distance / float(ramp_mm), 0.0, 1.0), 0.0).astype(np.float32)
    field = (distance <= float(ramp_mm) + 1e-9) & support
    return field, weight, distance


def generation_extent(field, halo):
    """``(start, slices, halo_clipped)``: every slice from the first to the last touching ``F`` plus ``halo`` slices
    each side where the frame allows."""
    touched = np.flatnonzero(np.asarray(field, bool).any(axis=(1, 2)))
    if not len(touched):
        raise ValueError("F is empty")
    n = np.asarray(field).shape[0]
    start = int(touched[0]) - int(halo)
    stop = int(touched[-1]) + 1 + int(halo)
    clipped = start < 0 or stop > n
    start, stop = max(start, 0), min(stop, n)
    return start, stop - start, bool(clipped)


def spillover_roi(field, weight, distance, support, coverage, min_distance_mm):
    """Answer 3's spillover ROI, fixed from pre-op inputs before generation: inside U (``coverage``), the brain
    support and F, outside ``R_union``, at least ``min_distance_mm`` from it and with weight above 0."""
    return (np.asarray(coverage, bool) & np.asarray(support, bool) & np.asarray(field, bool)
            & (distance >= float(min_distance_mm) - 1e-9) & (np.asarray(weight) > 0))


# ----------------------------------------------------------------------------------- per-patient geometry ----

class Envelopes:
    """One dev (or fixture) patient's locked scenario geometry, pre-op inputs only (card 6.2 to 6.4).

    ``q_set`` is locked before generation; ``R_union`` covers every R_q of the set (an invalid scenario stays in the
    union, so F never depends on which scenarios pass); F, weight, crop and slices are shared by every q, arm and flag.
    """

    def __init__(self, arrays, cfg, *, margin_mm, q_set):
        g = cfg["geometry"]
        self.spacing = spacing_of(arrays)
        if any(abs(s - 1.0) > 1e-6 for s in self.spacing):
            raise ValueError(f"The working-grid crop assumes the 1 mm frame, got spacing {self.spacing}")
        self.support = brain_support(arrays)
        self.core = core_of(arrays)
        self.frame_affine = np.asarray(arrays["frame_affine"], float)
        self.margin_mm, self.q_set = float(margin_mm), [float(q) for q in q_set]
        self.envelopes, self.records = {}, {}
        for q in self.q_set:
            self.envelopes[q], self.records[q] = inference_envelope(arrays, q, margin_mm, max_clip=g["max_clip_fraction"])
        self.union = np.zeros(self.support.shape, bool)
        for envelope in self.envelopes.values():
            self.union |= envelope
        self.field, self.weight, self.distance = edit_field(self.union, self.support, self.spacing, g["ramp_mm"])
        for q, envelope in self.envelopes.items():
            if (envelope & ~self.field).any():
                raise ValueError(f"R_q at q={q} leaves F")
        self.start, self.slices, self.halo_clipped = generation_extent(self.field, g["halo_slices"])
        self.zs = slice(self.start, self.start + self.slices)
        rep = cfg["representation"]
        self.crop = make_crop_map(self.support, crop_mm=rep["crop_mm"], out_px=rep["out_px"])
        self.coverage = np.zeros(self.support.shape, bool)  # U: crop coverage x generated slices
        self.coverage[self.zs] = self.crop["covered_yx"][None]
        self.crop_check = self._crop_check()
        self.sdf = {q: signed_distance(e, self.spacing, g["sdf_clip_mm"]) for q, e in self.envelopes.items()}
        self.latent = {q: latent_sdf(s, self.crop, self.zs) for q, s in self.sdf.items()}
        for q in self.q_set:
            check = negative_support(self.envelopes[q], self.latent[q], self.crop, self.zs)
            self.records[q]["negative_support"] = check
            if not check["pass"]:
                self.records[q]["problems"].append("a component of R has no negative latent SDF cell")
                self.records[q]["valid"] = False
        self.spill = spillover_roi(self.field, self.weight, self.distance, self.support, self.coverage,
                                   cfg["metrics"]["spillover"]["min_distance_mm"])
        self.source, self.levels = source_image(arrays, cfg["source"]["level_f"])
        self.guard_roi = guard_roi(self.core, self.coverage, self.support)

    def _crop_check(self):
        """Card 6.4 and Codex default 17: R_q, F and the halo slices must lie inside the generated crop before any GPU
        work; a miss is an implementation error to fix (CROP_FIX_REQUIRED), never a quiet NA."""
        covered = self.crop["covered_yx"][None]
        out = {"r_union_outside_crop": int((self.union & ~covered).sum()),
               "f_outside_crop": int((self.field & ~covered).sum()),
               "f_outside_slices": int(self.field.sum() - self.field[self.zs].sum()),
               "halo_clipped_by_frame": self.halo_clipped}
        out["status"] = ("OK" if not (out["r_union_outside_crop"] or out["f_outside_crop"] or out["f_outside_slices"])
                         else "CROP_FIX_REQUIRED")
        return out

    def valid(self, q):
        return bool(self.records[float(q)]["valid"])

    def sha256(self):
        """Hash of every locked input a generation unit depends on: q set, margin, envelopes, F, weight, slices."""
        digest = hashlib.sha256()
        for array in [self.frame_affine, self.field, self.weight, self.union, self.source] + [
                self.envelopes[q] for q in self.q_set]:
            a = np.ascontiguousarray(np.asarray(array))
            digest.update(str((a.dtype.str, a.shape)).encode())
            digest.update(a.tobytes())
        digest.update(json.dumps({"q": self.q_set, "margin": self.margin_mm, "start": self.start,
                                  "slices": self.slices}).encode())
        return digest.hexdigest()

    def record(self):
        voxel_ml = float(np.prod(self.spacing)) / 1000.0
        return {"q_set": self.q_set, "margin_mm": self.margin_mm, "slab_start": self.start, "slices": self.slices,
                "halo_clipped_by_frame": self.halo_clipped, "k_ml": float(self.core.sum()) * voxel_ml,
                "r_union_ml": float(self.union.sum()) * voxel_ml, "f_ml": float(self.field.sum()) * voxel_ml,
                "spill_voxels": int(self.spill.sum()), "guard_roi_voxels": int(self.guard_roi.sum()),
                "crop": self.crop_check, "levels": list(self.levels),
                "scenarios": {str(q): self.records[q] for q in self.q_set}, "sha256": self.sha256()}


def source_image(arrays, level_f):
    """Card 6.4's source: ``level_start`` at ``f`` in the fixed pre-op K (C4's ramp), the same for every q, arm and
    flag; and the patient's pre-op levels ``(mu, brain)`` that define ``f`` for every readout."""
    from .cavity_level import level_image
    from .scaffold import fill_value

    pre = np.asarray(arrays["pre_image"], np.float32)
    support = brain_support(arrays)
    mu = float(fill_value(pre, support))
    brain = float(np.median(np.asarray(pre, np.float64)[support]))
    value = mu + float(level_f) * (brain - mu)
    return level_image(pre, np.asarray(arrays["pre_label"]), spacing_of(arrays), value), (mu, brain)


def guard_roi(core, coverage, support):
    """Card 9.3.1's fixed roughness ROI: the interior (6 face neighbours) of K inside U and the brain support."""
    from .z_continuity import interior

    return interior(np.asarray(core, bool) & np.asarray(coverage, bool) & np.asarray(support, bool))


def train_infer_audit(r_train, r_infer, spacing):
    """Card 9.4: how close the training envelope (from the post-op weak reference) is to the inference one (q = 1,
    from pre-op K) on the same training patient: volume ratio, centroid offset, mean surface distance and HD95."""
    from .evaluation import hd95

    r_train, r_infer = np.asarray(r_train, bool), np.asarray(r_infer, bool)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    out = {"train_ml": float(r_train.sum()) * voxel_ml, "infer_ml": float(r_infer.sum()) * voxel_ml}
    if not (r_train.any() and r_infer.any()):
        return dict(out, volume_ratio=None, centroid_offset_mm=None, mean_surface_mm=None, hd95_mm=None)
    centroid = lambda m: np.argwhere(m).mean(axis=0) * np.asarray(spacing)
    surface = lambda m: m & ~ndimage.binary_erosion(m, structure=STRUCTURE_26)
    a, b = surface(r_train), surface(r_infer)
    da = ndimage.distance_transform_edt(~b, sampling=spacing)[a]
    db = ndimage.distance_transform_edt(~a, sampling=spacing)[b]
    out.update(volume_ratio=float(r_infer.sum() / r_train.sum()),
               centroid_offset_mm=float(np.linalg.norm(centroid(r_train) - centroid(r_infer))),
               mean_surface_mm=float(np.concatenate([da, db]).mean()), hd95_mm=hd95(r_infer, r_train, spacing))
    return out


def shifted_envelope(envelope, support, frame_affine, shift_mm):
    """Card 9.4's wrong SDF: R moved ``shift_mm`` along world x of the RAS frame affine (the voxel displacement comes
    from the affine, nearest voxel), cut to the brain support. Returns ``(shifted, record)``; an empty result is
    marked ``ABSENT_SDF_FALLBACK`` (the caller then uses +1 everywhere)."""
    affine = np.asarray(frame_affine, float)[:3, :3]
    ijk = np.linalg.solve(affine, np.array([float(shift_mm), 0.0, 0.0]))  # (i, j, k) = (X, Y, Z) array axes
    zyx = np.rint(ijk[::-1]).astype(int)
    envelope, support = np.asarray(envelope, bool), np.asarray(support, bool)
    moved = np.zeros_like(envelope)
    if all(abs(d) < n for d, n in zip(zyx, envelope.shape)):  # a shift beyond the frame leaves nothing
        src = tuple(slice(max(-d, 0), n - max(d, 0)) for d, n in zip(zyx, envelope.shape))
        dst = tuple(slice(max(d, 0), n - max(-d, 0)) for d, n in zip(zyx, envelope.shape))
        moved[dst] = envelope[src]
    shifted = moved & support
    kept = int(shifted.sum())
    record = {"shift_mm_world_x": float(shift_mm), "voxel_shift_zyx": [int(v) for v in zyx],
              "voxel_shift_exact": bool(np.allclose(ijk[::-1], zyx, atol=1e-6)), "source_voxels": int(envelope.sum()),
              "kept_voxels": kept, "clipped_voxels": int(envelope.sum()) - kept,
              "fallback": "ABSENT_SDF_FALLBACK" if kept == 0 else None}
    return shifted, record


# ------------------------------------------------------------------------------------------ saved units ----

def compose_unit(env, raw_images, raw_labels, raw_soft):
    """Card 6.4's composition of one generated unit in the 1 mm frame, for the generated slices ``env.zs``.

    ``raw_*`` are the decoded working-grid outputs (``[L, 512, 512]`` images and labels, ``[L, 3, 512, 512]`` soft class
    channels). Image: ``weight * decoded + (1 - weight) * source`` inside F, exactly the source elsewhere. Labels: the
    decoded labels mapped back (``labels_back``) inside U, background outside; nothing is cleaned or relabelled. Soft
    channels: mapped back per channel, 0 outside U. Returns ``(image, labels uint8, validity, soft)``.
    """
    from .scaffold import compose_edit
    from .working_grid import image_back, labels_back

    zs, crop = env.zs, env.crop
    frame_hw = env.support.shape[1:]
    validity = env.coverage[zs].copy()
    frame_image = image_back(np.asarray(raw_images, np.float32), crop, frame_hw)
    frame_labels = labels_back(np.asarray(raw_labels, np.uint8), crop, frame_hw).astype(np.uint8)
    source = np.asarray(env.source, np.float32)[zs]
    image, labels = compose_edit(frame_image, source, env.weight[zs], frame_labels,
                                 np.zeros(frame_labels.shape, np.uint8), validity)
    raw_soft = np.asarray(raw_soft, np.float32)
    soft = np.stack([image_back(raw_soft[:, c], crop, frame_hw) for c in range(raw_soft.shape[1])], axis=1)
    soft = np.where(validity[:, None] & np.isfinite(soft), np.clip(soft, 0.0, 1.0), 0.0).astype(np.float32)
    return image, labels.astype(np.uint8), validity, soft


def save_unit_files(folder, raw_images, raw_labels, image, labels, validity, soft):
    """Write a unit's ``raw.npz`` (working grid), ``composed.npz`` (frame) and ``soft.npz`` (frame); every file is
    written once and never overwritten (``evaluation.load_unit`` reads them back)."""
    from pathlib import Path

    from .e_eval import save_channel
    from .pilot import save_stack

    folder = Path(folder)
    composed = folder / "composed.npz"
    if composed.exists():
        raise FileExistsError(f"{composed}: a saved unit is never overwritten")
    save_stack(folder / "raw.npz", raw_images, raw_labels)
    partial = folder / "composed.partial.npz"
    np.savez_compressed(partial, image=np.asarray(image, np.float32), labels=np.asarray(labels, np.uint8),
                        validity=np.asarray(validity, bool))
    partial.replace(composed)
    save_channel(folder / "soft.npz", soft)
    return [folder / name for name in ("raw.npz", "composed.npz", "soft.npz")]
