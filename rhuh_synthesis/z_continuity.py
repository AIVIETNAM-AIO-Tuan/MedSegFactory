"""EXP-2026-012 (plan step 1A): do slices generated one at a time agree with their neighbours?

K1 renders every axial slice from its own noise. Only the 3D start image and the composition's 2-mm ramp tie
neighbouring slices together. This module reads saved stacks on the CPU, without a model:

- ``roughness``: the median |second difference| across slices (z) and within slices (y and x), and their ratio, on
  interior voxels (all 6 face neighbours in the set);
- ``label_change``: how often a labelled voxel's label differs from its neighbour's, along z and in-plane;
- ``session0_patient`` and ``w4_patient``: the readouts of one held-out patient on its generated slices, with the real
  references on the same voxels and the per-patient log excess over the largest real ratio;
- ``decide``: the pooled readings with the card's threshold and the step-4 branch mapped before the run.

The real references include each real scan after the working-grid round trip (bilinear crop to the grid, box average
back to the frame). That round trip smooths within the slice and not across slices, so it raises the ratio without any
generation; a generated ratio is compared with the largest real one.

No region tied to session 0's residual pieces is read, so session 0's primary readout stays unread.
"""

import numpy as np
from scipy import ndimage

from .e_eval import _bootstrap_mean, _stratified, composed_volume, volume_inputs
from .pilot import load_stack
from .representation import make_crop_map
from .residual_test import post_levels, pre_levels, to_f
from .scaffold import compose_edit
from .working_grid import crop_image, image_back

_CROSS = ndimage.generate_binary_structure(3, 1)
REAL = ("pre", "post", "pre_grid", "post_grid")
IMAGE_AND_MASK = ("image_session0", "image_w4", "mask_w4")
METRIC_VERSION_012 = "EXP-2026-012"  # every readout above ``absolute_readout``, unchanged
METRIC_VERSION = "EXP-2026-013-ab-v1"  # the readouts of EXP-2026-013 A + B (``absolute_readout`` and below)


# ---------------------------------------------------------------------------------------------- readouts ----

def interior(region):
    """Voxels of ``region`` whose 6 face neighbours all lie in ``region``; the array's border never counts."""
    return ndimage.binary_erosion(np.asarray(region, bool), structure=_CROSS, border_value=0)


def _box(mask, margin=1):
    index = np.argwhere(mask)
    low = np.maximum(index.min(axis=0) - margin, 0)
    high = index.max(axis=0) + margin + 1
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high))


def _second(values, axis):
    return np.abs(values - 0.5 * (np.roll(values, 1, axis) + np.roll(values, -1, axis)))


def roughness(image, voxels, *, min_voxels, yx_floor):
    """Median |second difference| along z and within the slice (y and x pooled) at interior ``voxels``, their ratio
    and the tail along z. None below ``min_voxels``; the ratio is None when the in-plane median is below ``yx_floor``.
    Raises if a value at or next to a voxel is not finite."""
    voxels = np.asarray(voxels, bool)
    n = int(voxels.sum())
    if n < min_voxels:
        return None
    box = _box(voxels)
    values, inside = np.asarray(image, np.float64)[box], voxels[box]
    parts = [_second(values, axis)[inside] for axis in range(3)]
    if not all(np.isfinite(part).all() for part in parts):
        raise FloatingPointError("Non-finite values at or next to the roughness voxels")
    z, yx = parts[0], np.concatenate(parts[1:])
    mz, myx = float(np.median(z)), float(np.median(yx))
    return {"voxels": n, "z": mz, "yx": myx, "ratio": mz / myx if myx > 0 and myx >= yx_floor else None,
            "z_p90": float(np.percentile(z, 90)), "z_p95": float(np.percentile(z, 95)), "z_max": float(z.max())}


def _changed(labels, axis):
    """Per voxel, the share of its two neighbours along ``axis`` with another label (0, 0.5 or 1)."""
    return 0.5 * ((labels != np.roll(labels, 1, axis)).astype(np.float64)
                  + (labels != np.roll(labels, -1, axis)).astype(np.float64))


def label_change(labels, voxels, *, min_voxels, yx_floor):
    """Among labelled (non-zero) interior ``voxels``: the mean share of the two z neighbours with another label, the
    same within the slice (y and x pooled), and their ratio (1 for an isotropic block). None below ``min_voxels``
    labelled voxels; the ratio is None when the in-plane share is below ``yx_floor``."""
    voxels = np.asarray(voxels, bool)
    labels = np.asarray(labels)
    labelled = voxels & (labels != 0)
    n = int(labelled.sum())
    if n < min_voxels:
        return None
    box = _box(voxels)
    values, inside = labels[box], labelled[box]
    z = float(_changed(values, 0)[inside].mean())
    yx = float(np.concatenate([_changed(values, axis)[inside] for axis in (1, 2)]).mean())
    return {"labelled": n, "z": z, "yx": yx, "ratio": z / yx if yx > 0 and yx >= yx_floor else None}


def zone_slices(core, fraction):
    """``{"middle", "poles"}`` boolean per slice: the core area is at least ``fraction`` of the largest area, or below
    it (slices without core belong to neither)."""
    area = np.asarray(core, bool).sum(axis=(1, 2))
    middle = (area >= fraction * area.max()) & (area > 0)
    return {"middle": middle, "poles": (area > 0) & ~middle}


def log_excess(generated, references):
    """log(generated ratio) - log(the largest reference ratio); None if the generated or every reference is missing."""
    refs = [r for r in references if r is not None]
    if generated is None or not refs or generated <= 0 or max(refs) <= 0:
        return None
    return float(np.log(generated) - np.log(max(refs)))


def _ratio(readout):
    return None if readout is None else readout["ratio"]


def _mean(values):
    values = list(values)
    return None if not values or any(v is None for v in values) else float(np.mean(values))


def _excess(generated, refs):
    return log_excess(_ratio(generated), [_ratio(refs[name]) for name in REAL])


# ------------------------------------------------------------------------------------------------ images ----

def grid_round_trip(image, crop, frame_hw):
    """A real image through the working grid and back, as generated slices are mapped: bilinear crop, box average."""
    return image_back(crop_image(image, crop), crop, frame_hw)


def slab_image(raw_images, crop, frame_hw, inputs):
    """Session 0's composed slab, as ``residual_test.composed_image`` builds it, without a sampler."""
    frame = image_back(raw_images, crop, frame_hw)
    zeros = np.zeros(frame.shape, np.uint8)
    image, _ = compose_edit(frame, inputs["images"]["level_start"], inputs["weight"], zeros, zeros,
                            np.zeros(frame.shape, bool), fixed_mask=True)
    return image


def post_label(arrays):
    """``(label, source)``: RHUH's post-op label, or LUMIERE's automated one (EXP-2026-005 stores it as
    ``post_label_unverified``). Read here only as a reference for how smooth labels are across slices, never as a
    target. ``(None, None)`` if the export holds neither."""
    for key in ("label", "post_label_unverified"):
        if key in arrays:
            return np.asarray(arrays[key]), key
    return None, None


def _check_stack(raw, slices, out_px, name):
    if raw.ndim != 3 or raw.shape != (slices, out_px, out_px):
        raise ValueError(f"{name}: stack shape {raw.shape}, expected {(slices, out_px, out_px)}")


def _slab_context(arrays, inputs, crop_mm, out_px):
    zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
    crop = make_crop_map(arrays["pre_foreground"], crop_mm=crop_mm, out_px=out_px)
    frame_hw = tuple(np.asarray(arrays["pre_label"]).shape[1:])
    support = crop["covered_yx"][None] & np.asarray(arrays["pre_foreground"], bool)[zs]
    valid = (np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool))[zs]
    pre = np.asarray(arrays["pre_image"], np.float32)[zs]
    post = np.asarray(arrays["post_image"], np.float32)[zs]
    levels = {"pre": pre_levels(arrays), "post": post_levels(arrays)}
    real = {"pre": (pre, levels["pre"]), "post": (post, levels["post"]),
            "pre_grid": (grid_round_trip(pre, crop, frame_hw), levels["pre"]),
            "post_grid": (grid_round_trip(post, crop, frame_hw), levels["post"])}
    return zs, crop, frame_hw, support & valid, real, levels


def session0_patient(arrays, inputs, stack_of, keys, *, crop_mm, out_px, cfg):
    """Session 0's readouts of one patient on its slab: the interior core voxels (support, post-op defined).

    ``inputs`` are ``residual_test.session_inputs``; ``stack_of(arm, seed)`` gives a saved stack's path; ``keys`` the
    (arm, seed) pairs. Returns the references, every generated readout, its log excess and the patient's mean q.
    """
    _, crop, frame_hw, usable, real, levels = _slab_context(arrays, inputs, crop_mm, out_px)
    voxels = interior(np.asarray(inputs["core"], bool) & usable)
    v, r = cfg["voxels"], cfg["roughness"]

    def read(image, image_levels):
        return roughness(to_f(image, image_levels), voxels, min_voxels=v["min_voxels"], yx_floor=r["yx_floor"])

    refs = {name: read(image, image_levels) for name, (image, image_levels) in real.items()}
    refs["start"] = read(inputs["images"]["level_start"], levels["pre"])
    generated, excess = {}, {}
    for arm, seed in keys:
        key = f"{arm}_seed{seed}"
        raw, _ = load_stack(stack_of(arm, seed))
        _check_stack(raw, inputs["slices"], out_px, key)
        generated[key] = read(slab_image(raw, crop, frame_hw, inputs), levels["pre"])
        excess[key] = _excess(generated[key], refs)
    return {"voxels": int(voxels.sum()), "slices": inputs["slices"], "references": refs, "generated": generated,
            "excess": excess, "q": _mean(excess.values())}


def w4_patient(arrays, stack_of, seeds, *, crop_mm, out_px, cfg):
    """W4's readouts of one patient on the slices it generated (every slice touching E): images on the interior core
    voxels, also split into the middle and the poles, and masks on the interior of M on those slices.
    ``stack_of(seed)`` gives a saved W4 stack's path. Also returns the composed volumes of each seed for figures."""
    inputs = volume_inputs(arrays)
    zs, _, _, usable, real, levels = _slab_context(arrays, inputs, crop_mm, out_px)
    v, r, m = cfg["voxels"], cfg["roughness"], cfg["mask"]
    core = np.asarray(inputs["core"], bool)
    zones = zone_slices(core, v["pole_area_fraction"])
    base = interior(core & usable)
    voxels = {"all": base, "middle": base & zones["middle"][:, None, None],
              "poles": base & zones["poles"][:, None, None]}
    mask_voxels = interior(np.asarray(inputs["mask_region"], bool) & usable)

    def read(image, image_levels):
        f = to_f(image, image_levels)
        return {zone: roughness(f, region, min_voxels=v["min_voxels"], yx_floor=r["yx_floor"])
                for zone, region in voxels.items()}

    def labels_read(labels):
        return label_change(labels, mask_voxels, min_voxels=v["min_voxels"], yx_floor=m["yx_floor"])

    refs = {name: read(image, image_levels) for name, (image, image_levels) in real.items()}
    refs["start"] = read(inputs["images"]["scaffold"], levels["pre"])
    post, post_source = post_label(arrays)
    mask_refs = {"pre": labels_read(np.asarray(arrays["pre_label"])[zs]),
                 "post": None if post is None else labels_read(post[zs])}
    generated, masks, excess, mask_excess, volumes = {}, {}, {}, {}, {}
    for seed in seeds:
        key = f"seed{seed}"
        path = stack_of(seed)
        raw, _ = load_stack(path)
        _check_stack(raw, inputs["slices"], out_px, f"W4 {key}")
        image, label, _, _ = composed_volume(arrays, inputs, path, crop_mm=crop_mm, out_px=out_px)
        volumes[key] = (image, label)
        generated[key], masks[key] = read(image[zs], levels["pre"]), labels_read(label[zs])
        excess[key] = {zone: _excess(generated[key][zone], {n: refs[n][zone] for n in REAL}) for zone in voxels}
        mask_excess[key] = log_excess(_ratio(masks[key]), [_ratio(mask_refs["pre"]), _ratio(mask_refs["post"])])
    q = {zone: _mean(excess[k][zone] for k in excess) for zone in voxels}
    pole_excess = None if q["poles"] is None or q["middle"] is None else q["poles"] - q["middle"]
    readout = {"voxels": {zone: int(region.sum()) for zone, region in voxels.items()},
               "mask_voxels": int(mask_voxels.sum()), "slab_start": inputs["slab_start"], "slices": inputs["slices"],
               "zone_slices": {zone: int(s.sum()) for zone, s in zones.items()}, "references": refs,
               "mask_references": mask_refs, "post_label_source": post_source, "generated": generated,
               "masks": masks, "excess": excess,
               "mask_excess": mask_excess, "q": q["all"], "q_zones": q, "pole_excess": pole_excess,
               "q_mask": _mean(mask_excess.values())}
    return readout, volumes


# ----------------------------------------------------------------------------------------------- decision ----

def pooled(values, cohort_of, bootstrap):
    """Pooled mean of per-patient log values (equal weights, stratified bootstrap by cohort), with its geometric form.
    None when fewer than 2 patients have a value."""
    usable = {label: value for label, value in values.items() if value is not None}
    if len(usable) < 2:
        return None
    cohorts = sorted({cohort_of[label] for label in usable})

    def by(vals, cohort):
        return [vals[label] for label in sorted(vals) if cohort_of[label] == cohort]

    draws = _stratified(cohorts, by, usable, bootstrap)
    mean, low, high = _bootstrap_mean({c: by(usable, c) for c in cohorts}, draws)
    return {"n": len(usable), "na": sorted(set(values) - set(usable)), "log_mean": mean, "ci95_log": [low, high],
            "geo_mean": float(np.exp(mean)), "ci95": [float(np.exp(low)), float(np.exp(high))]}


def reading(pool, threshold, words=("FLICKER", "NONE")):
    """The card's rule: ``words[0]`` if the lower bound > T, ``words[1]`` if the upper bound < T, else INCONCLUSIVE."""
    if pool is None:
        return "NA"
    t = float(np.log(threshold))
    if pool["ci95_log"][0] > t:
        return words[0]
    if pool["ci95_log"][1] < t:
        return words[1]
    return "INCONCLUSIVE"


def decide(session0, w4, cohort_of, cfg):
    """Every reading of the card and the step-4 branch, in order of priority.

    ``session0`` and ``w4`` map V labels to patient readouts."""
    t, boot = cfg["rule"]["threshold"], cfg["bootstrap"]
    pools = {"image_session0": pooled({k: e["q"] for k, e in session0.items()}, cohort_of, boot),
             "image_w4": pooled({k: e["q"] for k, e in w4.items()}, cohort_of, boot),
             "poles_w4": pooled({k: e["pole_excess"] for k, e in w4.items()}, cohort_of, boot),
             "mask_w4": pooled({k: e["q_mask"] for k, e in w4.items()}, cohort_of, boot)}
    readings = {key: reading(pools[key], t) for key in IMAGE_AND_MASK}
    readings["poles_w4"] = reading(pools["poles_w4"], t, ("POLES", "NOT"))
    step4 = []
    if any(readings[k] == "FLICKER" for k in IMAGE_AND_MASK):
        step4.append("correlated noise first (sampling only, on K1; measured again with this card's readouts)")
    if readings["poles_w4"] == "POLES":
        step4.append("pre-op neighbour channels (a training change; its own card)")
    if not step4:
        clean = all(readings[k] == "NONE" for k in IMAGE_AND_MASK) and readings["poles_w4"] == "NOT"
        step4.append("no fix: 2.5D stays in the backlog" if clean else "the researcher decides with the figures")
    return {"threshold": t, "pools": pools, "readings": readings, "step4": step4}


def _round(value, digits=4):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v, digits) for v in value]
    return value


def _ratios(readouts, zone=None):
    return {name: _ratio(r if zone is None else r[zone]) for name, r in readouts.items()}


def summary(session0, w4, cohort_of, decision):
    """The numbers to send back, by V label and cohort only: readings, pools, and per patient the excess, the real and
    generated ratios, the voxel counts and the z tail. Session 0's arms are summarized as the geometric mean of their
    seeds' ratios."""
    pools = {k: None if p is None else {"n": p["n"], "na": p["na"], "geo_mean": p["geo_mean"], "ci95": p["ci95"]}
             for k, p in decision["pools"].items()}
    out = {"readings": decision["readings"], "step4": decision["step4"], "threshold": decision["threshold"],
           "pools": pools, "w4": {}, "session0": {}}
    for label, e in sorted(w4.items()):
        out["w4"][label] = {
            "cohort": cohort_of[label], "slices": e["slices"], "zone_slices": e["zone_slices"], "voxels": e["voxels"],
            "mask_voxels": e["mask_voxels"], "q": e["q"], "q_zones": e["q_zones"], "pole_excess": e["pole_excess"],
            "q_mask": e["q_mask"], "post_label_source": e["post_label_source"],
            "real_ratio": _ratios(e["references"], "all"),
            "w4_ratio": {k: _ratio(g["all"]) for k, g in e["generated"].items()},
            "z_p95": {"pre": None if e["references"]["pre"]["all"] is None else e["references"]["pre"]["all"]["z_p95"],
                      **{k: None if g["all"] is None else g["all"]["z_p95"] for k, g in e["generated"].items()}},
            "mask_ratio": {**_ratios(e["mask_references"]), **_ratios(e["masks"])}}
    for label, e in sorted(session0.items()):
        arms = sorted({key.split("_seed")[0] for key in e["generated"]})
        by_arm = {}
        for arm in arms:
            values = [_ratio(g) for key, g in e["generated"].items() if key.split("_seed")[0] == arm]
            by_arm[arm] = (None if any(v is None or v <= 0 for v in values)
                           else float(np.exp(np.mean(np.log(values)))))
        out["session0"][label] = {"cohort": cohort_of[label], "voxels": e["voxels"], "q": e["q"],
                                  "real_ratio": _ratios({n: e["references"][n] for n in (*REAL, "start")}),
                                  "arm_ratio": by_arm}
    return _round(out)


# ------------------------------------------------------------------- EXP-2026-013 A + B: absolute readouts ----

def check_unit_spacing(spacing, tolerance=1e-6):
    """The new readouts are defined on the isotropic 1-mm frame only (card 8.2)."""
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != 3 or any(abs(s - 1.0) > tolerance for s in spacing):
        raise ValueError(f"The readouts need a 1 x 1 x 1 mm frame, got spacing {spacing}")
    return spacing


def absolute_readout(f_image, voxels, *, spacing, min_voxels, yx_floor):
    """``roughness`` (r_z, r_yx and the z tail, f units per 1-mm step) on the 1-mm frame, tagged with the metric
    version. None below ``min_voxels``. A generated r_z of 0 is returned as such (flat), never floored."""
    check_unit_spacing(spacing)
    out = roughness(f_image, voxels, min_voxels=min_voxels, yx_floor=yx_floor)
    return None if out is None else dict(out, metric_version=METRIC_VERSION)


def reference_band(references):
    """``{"min", "max", "min_p95", "max_p95", "usable"}`` over the four real references' r_z (and z_p95). Usable only
    when all four exist and are finite and positive on the same voxels (card 8.2); otherwise NA-band."""
    rows = [references.get(name) for name in REAL]
    if any(r is None for r in rows):
        return {"usable": False, "reason": "a real reference is below the voxel floor"}
    zs, p95 = [r["z"] for r in rows], [r["z_p95"] for r in rows]
    if not all(np.isfinite(v) and v > 0 for v in zs + p95):
        return {"usable": False, "reason": "a real reference is zero or not finite"}
    return {"usable": True, "min": float(min(zs)), "max": float(max(zs)), "min_p95": float(min(p95)),
            "max_p95": float(max(p95))}


def boundary_geometry(cavity, usable, spacing, band_mm):
    """The scenario cavity's boundary band and its normals, from pre-op and scenario inputs only.

    ``band``: voxels within ``band_mm`` of the boundary on either side (distance to the other side), whose six face
    neighbours all lie in ``usable``, so central differences are defined. ``normals`` [3, Z, Y, X]: the unit gradient
    of the signed distance (positive outside the cavity), in mm. Fixed before any output is read.
    """
    check_unit_spacing(spacing)
    cavity, usable = np.asarray(cavity, bool), np.asarray(usable, bool)
    if not cavity.any() or cavity.all():
        return {"band": np.zeros(cavity.shape, bool), "normals": np.zeros((3,) + cavity.shape)}
    outside = ndimage.distance_transform_edt(~cavity, sampling=spacing)
    inside = ndimage.distance_transform_edt(cavity, sampling=spacing)
    signed = np.where(cavity, -inside, outside)
    band = (cavity & (inside <= band_mm + 1e-9)) | (~cavity & (outside <= band_mm + 1e-9))
    band &= interior(usable)
    grad = np.stack(np.gradient(signed, *spacing))
    norm = np.sqrt((grad ** 2).sum(axis=0))
    normals = np.divide(grad, norm, out=np.zeros_like(grad), where=norm > 0)
    band &= norm > 0
    return {"band": band, "normals": normals}


def normal_gradient(f_image, geometry, *, min_voxels):
    """Median |grad f . n| over the boundary band (f units per mm); None below ``min_voxels`` band voxels."""
    band = geometry["band"]
    n = int(band.sum())
    if n < min_voxels:
        return None
    f = np.asarray(f_image, np.float64)
    box = _box(band)
    grads = np.stack(np.gradient(f[box]))  # spacing 1 mm, checked in boundary_geometry
    values = np.abs((grads * geometry["normals"][(slice(None),) + box]).sum(axis=0))[band[box]]
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite gradient in the boundary band")
    return {"voxels": n, "median": float(np.median(values)), "metric_version": METRIC_VERSION}


def region_iqr(f_image, region, *, min_voxels):
    """IQR of f over ``region`` (the cavity's texture); None below ``min_voxels``."""
    region = np.asarray(region, bool)
    if int(region.sum()) < min_voxels:
        return None
    values = np.asarray(f_image, np.float64)[region]
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite values in the IQR region")
    q1, q3 = np.percentile(values, [25, 75])
    return float(q3 - q1)


def seed_spread(f_images, region, *, min_voxels):
    """Mean over seed pairs of the mean |difference| of f inside ``region`` (seed diversity); None below the floor."""
    region = np.asarray(region, bool)
    images = [np.asarray(image, np.float64) for image in f_images]
    if int(region.sum()) < min_voxels or len(images) < 2:
        return None
    pairs = [(a, b) for k, a in enumerate(images) for b in images[k + 1:]]
    values = [float(np.abs(a[region] - b[region]).mean()) for a, b in pairs]
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite values in the seed-spread region")
    return float(np.mean(values))


# ------------------------------------------------------------------------------------------------ figures ----

def spliced(full, part, start):
    """``full`` with ``part`` written over the slices from ``start``."""
    out = np.array(full, copy=True)
    out[start : start + len(part)] = part
    return out


def patient_figure(path, panels, core, *, window, margin_mm, spacing=(1.0, 1.0, 1.0), slab=None, title=""):
    """Coronal, sagittal and axial views through the core's centre, one row per ``(name, volume)`` panel, cropped to
    the core's box plus ``margin_mm``. Float volumes are f images in ``window``; integer volumes are label maps. The
    core's outline is drawn in every view and the generated slices' ends as dashed lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    core = np.asarray(core, bool)
    centre = np.round(ndimage.center_of_mass(core)).astype(int)
    index = np.argwhere(core)
    pad = np.ceil(margin_mm / np.asarray(spacing, float)).astype(int)
    low = np.maximum(index.min(axis=0) - pad, 0)
    high = np.minimum(index.max(axis=0) + pad + 1, core.shape)
    z, y, x = (slice(int(a), int(b)) for a, b in zip(low, high))
    views = (("coronal", lambda vol: vol[z, centre[1], x]), ("sagittal", lambda vol: vol[z, y, centre[2]]),
             ("axial", lambda vol: vol[centre[0], y, x]))
    fig, axes = plt.subplots(len(panels), 3, figsize=(10, 3.2 * len(panels)), squeeze=False)
    for row, (name, volume) in enumerate(panels):
        volume = np.asarray(volume)
        labels = np.issubdtype(volume.dtype, np.integer)
        for col, (view, cut) in enumerate(views):
            ax = axes[row][col]
            if labels:
                ax.imshow(cut(volume), cmap="viridis", vmin=0, vmax=3, origin="lower", interpolation="nearest")
            else:
                ax.imshow(cut(volume), cmap="gray", vmin=window[0], vmax=window[1], origin="lower",
                          interpolation="nearest")
            ax.contour(cut(core.astype(float)), levels=[0.5], colors="tab:orange", linewidths=0.8)
            if slab is not None and view != "axial":
                for edge in slab:
                    if low[0] <= edge <= high[0]:
                        ax.axhline(edge - low[0] - 0.5, color="tab:cyan", linestyle="--", linewidth=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name} | {view}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


__all__ = ["METRIC_VERSION", "METRIC_VERSION_012", "REAL", "absolute_readout", "boundary_geometry",
           "check_unit_spacing", "decide", "grid_round_trip", "interior", "label_change", "log_excess",
           "normal_gradient", "patient_figure", "pooled", "post_label", "reading", "reference_band", "region_iqr",
           "roughness", "seed_spread", "session0_patient", "slab_image", "spliced", "summary", "w4_patient",
           "zone_slices"]
