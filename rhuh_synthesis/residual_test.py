"""EXP-2026-011 session 0: does a fixed residual-tumour label make K1's image enhance at the pieces?

The card ``experiments/registry/EXP-2026-011.md`` holds the design and the frozen rules; the settings are the
``session0`` block of ``configs/experiments/EXP-2026-011.json``. On EXP-2026-010's test slab (``cavity_test.test_inputs``:
the 12 slices with the largest pre-op core, the core started at level f = 0.5, the same residual scenario), four arms
hold the mask fixed and share the image start, the base noise and t = 501:

- A08: the pre-op core labelled cavity at the training-range value p = 0.8 (``codec.encode_soft_cavity_channels``);
- B: the empty mask (``test_r1``'s arm B, replayed);
- R: the residual pieces labelled ID 3, the rest of the core cavity at p = 0.8;
- N: the same cavity, the pieces left as background. R and N share one ID-1 map and one prompt set.

Readouts are taken on the composed image (the decoded slab blended over the arm's start with ``edit_weight``) in the
patient's own level units f = (value - mu) / (brain - mu). Real post-op scans are read only for target-informed,
descriptive readouts and, on training patients only, for the calibration of the thresholds. Scenario pieces are
synthetic labels, never ground truth, and nothing here names a patient.
"""
import numpy as np
import torch
from scipy import ndimage

from .codec import CLASS_IDS, decode_mask_channels, encode_soft_cavity_channels
from .controls import frame_spacing
from .core_signal import MAD_SCALE, compare_wall, wall_region
from .evaluation import physical_dilation, stable_roi
from .localized_wiring import choose_slab
from .scaffold import compose_edit, core_mask, fill_value
from .working_grid import crop_image

CAVITY_ID, ENHANCING_ID = 1, 3
ARM_NAMES = ("A08", "B", "R", "N")
_BASE = {"sampler": "localized", "image": "level_start", "t_start": "main", "mask_stream": "fixed"}
ARMS = {
    "A08": dict(_BASE, mask="soft_A08", scenario="cavity"),
    "B": dict(_BASE, mask="start_empty", scenario="cavity"),  # equal to cavity_test.ARM_B
    "R": dict(_BASE, mask="soft_R", scenario="cavity_residual"),
    "N": dict(_BASE, mask="soft_N", scenario="cavity_residual"),
}
GATE1_STATS = ("level", "iqr", "boundary")


# ------------------------------------------------------------------------------------------------ inputs ----

def session_inputs(arrays, test_cfg, d2_cfg, rank, *, cavity_value, ring_mm, slab=None):
    """``cavity_test.test_inputs`` plus the soft cavity maps, the residual-scenario prompts and the readout regions.

    Frame-space, cut to the slab. ``soft_p["full"]`` is ``cavity_value`` on the core inside M (arm A08);
    ``soft_p["carved"]`` the same without the pieces (arms R and N). Regions: ``ring`` (within ``ring_mm`` of the
    pieces, outside them) and ``shell`` (``core_signal.wall_region``). The far tissue comes from ``far_region``.
    ``slab`` passes to ``test_inputs`` (an explicit ``(start, slices)``; by default session 0's slab).
    """
    from .cavity_test import test_inputs

    if not 0.0 < cavity_value <= 1.0:
        raise ValueError("cavity_value must lie in (0, 1]")
    inputs = test_inputs(arrays, test_cfg, d2_cfg, rank, slab=slab)
    core, pieces, mask_region = inputs["core"], inputs["pieces"], inputs["mask_region"]
    full = (core & mask_region).astype(np.float32) * np.float32(cavity_value)
    carved = np.where(pieces, 0.0, full).astype(np.float32)
    inputs["soft_p"] = {"full": full, "carved": carved, "value": float(cavity_value)}
    inputs["scenario_ids"]["cavity_residual"] = [
        tuple(sorted(set(ids) | {CAVITY_ID})) if core[k].any() else tuple(ids)
        for k, ids in enumerate(inputs["scenario_ids"]["residual"])]
    zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
    pre_label = np.asarray(arrays["pre_label"])
    spacing = inputs["spacing"]
    inputs["ring"] = (physical_dilation(pieces, spacing, ring_mm) & ~pieces) if pieces.any() else np.zeros_like(pieces)
    inputs["shell"] = wall_region(pre_label, spacing)[zs]
    return inputs


def far_region(arrays, inputs, stable_mm):
    """The stable region (pre-op foreground beyond ``stable_mm`` of every pre-op label) on the slab."""
    zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
    return stable_roi(np.asarray(arrays["pre_foreground"], bool), np.asarray(arrays["pre_label"]), inputs["spacing"],
                      stable_mm)[zs]


# ------------------------------------------------------------------------------------------ soft masks ----

def soft_mask_latents(vae, labels, p, *, batch=8):
    """Clean mask latents ``[N, 4, h, w]`` of label maps with a graded cavity channel, encoded like
    ``overfit.mask_latents`` (posterior mean times the scaling factor). With ``p = 0`` they equal the hard codec's."""
    reference = next(vae.parameters())
    parts = []
    with torch.no_grad():
        for start in range(0, len(labels), batch):
            x = encode_soft_cavity_channels(np.asarray(labels[start : start + batch]), np.asarray(p[start : start + batch]))
            x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            parts.append(vae.encode(x.to(device=reference.device, dtype=reference.dtype)).latent_dist.mean.float().cpu())
    return torch.cat(parts) * float(vae.config.scaling_factor)


def grid_p(p_slab, crop):
    """A soft map on the working grid: cropped like the images (bilinear) and clipped to [0, 1]."""
    return np.clip(crop_image(np.asarray(p_slab, np.float32), crop), 0.0, 1.0).astype(np.float32)


def add_soft_sources(sampler, inputs, vae, *, batch=8):
    """Encode A08's, R's and N's fixed masks into ``sampler.mask_sources``; returns their grid labels and maps.

    R and N share one map: it is zeroed wherever R's grid label is not 0, so only the pieces' label differs.
    """
    labels = sampler.grid["masks"]
    p_full = grid_p(inputs["soft_p"]["full"], sampler.crop)
    p_full[labels["start_empty"] != 0] = 0.0
    p_carved = grid_p(inputs["soft_p"]["carved"], sampler.crop)
    p_carved[labels["start_pieces"] != 0] = 0.0
    sources = {"A08": (labels["start_empty"], p_full), "R": (labels["start_pieces"], p_carved),
               "N": (labels["start_empty"], p_carved)}
    for name, (lab, p) in sources.items():
        sampler.mask_sources[f"soft_{name}"] = soft_mask_latents(vae, lab, p, batch=batch)
    return sources


def decoded_masks(vae, latents, *, batch=8):
    """Raw decoder output ``[N, 3, H, W]`` of scaled mask latents (as in ``e_eval.mask_channel_maps``)."""
    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    parts = []
    with torch.no_grad():
        for start in range(0, len(latents), batch):
            z = latents[start : start + batch].to(device=reference.device, dtype=reference.dtype) / scale
            parts.append(vae.decode(z).sample.float().cpu().numpy())
    return np.concatenate(parts).astype(np.float32)


def _dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = int(a.sum() + b.sum())
    return None if total == 0 else 2.0 * float((a & b).sum()) / total


def vae_check(vae, sampler, sources, rule, *, batch=8):
    """The session's VAE round trip of the fixed masks (Codex K08), per the card. Returns the numbers and ``pass``."""
    id1 = tuple(CLASS_IDS).index(CAVITY_ID)
    decoded = {name: decoded_masks(vae, sampler.mask_sources[f"soft_{name}"], batch=batch) for name in sources}
    labels = {name: decode_mask_channels(values) for name, values in decoded.items()}
    pieces = np.asarray(sources["R"][0]) == ENHANCING_ID
    out = {"pieces_grid_pixels": int(pieces.sum())}
    out["R_id3_dice"] = _dice(labels["R"] == ENHANCING_ID, pieces)
    out["N_false_id3_share"] = (None if not pieces.any()
                                else float((labels["N"] == ENHANCING_ID)[pieces].mean()))
    for name in ("A08", "R"):
        p = np.asarray(sources[name][1])
        unit = np.clip(decoded[name][:, id1] / 2.0 + 0.5, 0.0, 1.0)
        out[f"{name}_id1_mae"] = None if not (p > 0).any() else float(np.abs(unit[p > 0] - p[p > 0]).mean())
    ok = (out["R_id3_dice"] is not None and out["R_id3_dice"] >= rule["id3_dice_min"]
          and out["N_false_id3_share"] is not None and out["N_false_id3_share"] <= rule["n_false_id3_max"]
          and all(out[f"{n}_id1_mae"] is not None and out[f"{n}_id1_mae"] <= rule["id1_mae_max"] for n in ("A08", "R")))
    out["pass"] = bool(ok)
    return out


# ---------------------------------------------------------------------------------------------- readouts ----

def pre_levels(arrays):
    """``(mu, brain)`` of the pre-op image, as ``cavity_test.test_inputs`` sets the level start."""
    pre = np.asarray(arrays["pre_image"], np.float32)
    foreground = np.asarray(arrays["pre_foreground"], bool)
    return float(fill_value(pre, foreground)), float(np.median(np.asarray(pre, np.float64)[foreground]))


def post_levels(arrays):
    """``(mu, brain)`` of the real post-op image over the post-op foreground inside the support."""
    post = np.asarray(arrays["post_image"], np.float32)
    valid = np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool)
    return float(fill_value(post, valid)), float(np.median(np.asarray(post, np.float64)[valid]))


def to_f(values, levels):
    mu, brain = levels
    if not brain > mu:
        raise ValueError("The brain level must lie above mu")
    return (np.asarray(values, np.float64) - mu) / (brain - mu)


def region_median(image, region):
    """Median over ``region``; None for an empty region. Raises on a non-finite value inside it."""
    region = np.asarray(region, bool)
    if not region.any():
        return None
    values = np.asarray(image, np.float64)[region]
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite values inside a readout region")
    return float(np.median(values))


def composed_image(sampler, inputs, raw_images, base="level_start"):
    """The decoded slab mapped back to the frame and blended over the arm's start with ``edit_weight``."""
    frame = sampler.to_frame_image(raw_images)
    zeros = np.zeros(frame.shape, np.uint8)
    image, _ = compose_edit(frame, inputs["images"][base], inputs["weight"], zeros, zeros, np.zeros(frame.shape, bool),
                            fixed_mask=True)
    return image


def generated_support(sampler, arrays, inputs):
    zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
    return sampler.crop["covered_yx"][None] & np.asarray(arrays["pre_foreground"], bool)[zs]


def common_core(arrays, inputs, support):
    """The core where the generated, scaffold and real images are all defined (Gate 1's region)."""
    zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
    post = np.asarray(arrays["post_foreground"], bool)[zs] & np.asarray(arrays["post_support"], bool)[zs]
    return inputs["core"] & support & post


def gate1_stats(f_image, core, spacing, band_mm):
    """Level (median f), heterogeneity (IQR of f) and boundary (mean |grad f| per mm within ``band_mm`` of the
    core's boundary, both sides) of one image on the slab. ``core`` is the scored core; the boundary is that of
    the scored core, so every image is read on the same voxels."""
    core = np.asarray(core, bool)
    if not core.any():
        return {name: None for name in GATE1_STATS}
    f = np.asarray(f_image, np.float64)
    values = f[core]
    q1, q3 = np.percentile(values, [25, 75])
    inside = ndimage.distance_transform_edt(core, sampling=spacing)
    outside = ndimage.distance_transform_edt(~core, sampling=spacing)
    band = (core & (inside <= band_mm + 1e-9)) | (~core & (outside <= band_mm + 1e-9))
    gradient = np.sqrt(sum(g ** 2 for g in np.gradient(f, *spacing)))
    finite = band & np.isfinite(gradient)
    return {"level": float(np.median(values)), "iqr": float(q3 - q1),
            "boundary": None if not finite.any() else float(gradient[finite].mean()),
            "band_voxels": int(finite.sum())}


def bright_excess(image, region, far, *, z_min, min_far_voxels):
    """Share of ``region`` with z >= ``z_min`` minus the same share over ``far``; z against the far tissue's median
    and 1.4826 x MAD. None when the region is empty or the far tissue is too small or flat."""
    image = np.asarray(image, np.float64)
    region, far = np.asarray(region, bool), np.asarray(far, bool)
    if not region.any() or far.sum() < min_far_voxels:
        return None
    reference = image[far]
    if not np.isfinite(reference).all() or not np.isfinite(image[region]).all():
        raise FloatingPointError("Non-finite values in the bright-check regions")
    median = float(np.median(reference))
    spread = float(np.median(np.abs(reference - median)) * MAD_SCALE)
    if not spread > 0:
        return None
    bright = lambda values: float(np.mean((values - median) / spread >= z_min))
    return bright(image[region]) - bright(reference)


def image_readouts(image, f_levels, regions, cfg, spacing):
    """Every readout of one composed image: raw medians per region, Gate 1's statistics and the bright excess."""
    out = {name: region_median(image, regions[name]) for name in ("core", "pieces", "ring", "control")}
    out["gate1"] = gate1_stats(to_f(image, f_levels), regions["gate1_core"], spacing, cfg["gate1"]["boundary_band_mm"])
    fb = cfg["false_bright"]
    out["bright_excess"] = bright_excess(image, regions["core_wall"], regions["far"], z_min=fb["z_min"],
                                         min_far_voxels=fb["min_far_voxels"])
    return out


def readout_regions(sampler, arrays, inputs, stable_mm):
    support = generated_support(sampler, arrays, inputs)
    far = far_region(arrays, inputs, stable_mm) & support
    return {"core": inputs["core"] & support, "pieces": inputs["pieces"] & support, "ring": inputs["ring"] & support,
            "control": inputs["control"] & support, "gate1_core": common_core(arrays, inputs, support),
            "core_wall": (inputs["core"] | inputs["shell"]) & support, "far": far}


def reference_readouts(arrays, inputs, regions, cfg):
    """The scaffold (pre-op levels) and the real post-op scan (its own levels); descriptive.

    The real scan is read only where it is defined (the post-op foreground inside the support); Gate 1's core is
    already restricted so, and every image shares it.
    """
    zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
    spacing = inputs["spacing"]
    valid = np.asarray(arrays["post_foreground"], bool)[zs] & np.asarray(arrays["post_support"], bool)[zs]
    real_regions = {name: region & valid for name, region in regions.items()}
    scaffold = image_readouts(inputs["images"]["scaffold"], pre_levels(arrays), regions, cfg, spacing)
    real = image_readouts(np.asarray(arrays["post_image"], np.float32)[zs], post_levels(arrays), real_regions, cfg,
                          spacing)
    return {"scaffold": scaffold, "real": real}


# ---------------------------------------------------------------------------------------------- the run ----

def run_patient(arrays, inputs, *, models, text_config, seeds, starts, batch, cfg, stack_dir, tag, arms=ARM_NAMES,
                progress=None):
    """Session 0 (or 2) for one patient: the VAE check, then every arm and seed, each image saved, with its readouts.

    Returns ``{"vae_check", "pieces_voxels", "seeds": {seed: {arm: readouts}, "batch_pairs"}, "references"}``. If the
    VAE check fails, no arm is sampled.
    """
    from pathlib import Path

    from .e_eval import _sample
    from .localized_wiring import SlabSampler
    from .pilot import save_stack

    say = progress or (lambda *_: None)
    m = models
    sampler = SlabSampler(inputs, arrays, vae=m["vae"], encode_text=m["encode_text"], text_config=text_config,
                          codec=m["codec"], crop_mm=m["crop_mm"], out_px=m["out_px"], device=m["device"], batch=batch)
    if m["codec"] != "class_separated_rgb":
        raise ValueError("The soft cavity channel is defined for the class-separated codec only")
    sources = add_soft_sources(sampler, inputs, m["vae"], batch=batch)
    check = vae_check(m["vae"], sampler, sources, cfg["vae_check"], batch=batch)
    regions = readout_regions(sampler, arrays, inputs, cfg["false_bright"]["stable_mm"])
    out = {"vae_check": check, "pieces_voxels": int(regions["pieces"].sum()),
           "references": reference_readouts(arrays, inputs, regions, cfg), "seeds": {}}
    say(f"VAE check {'passed' if check['pass'] else 'FAILED'}: R Dice {check['R_id3_dice']}, "
        f"N false {check['N_false_id3_share']}, ID-1 MAE {check['A08_id1_mae']} / {check['R_id1_mae']}")
    if not check["pass"]:
        return out
    levels = pre_levels(arrays)
    for seed in seeds:
        row = {"batch_pairs": {}}
        for arm in arms:
            result, batch = _sample(sampler, ARMS[arm], seed, unet=m["unet"], scheduler=m["scheduler"], starts=starts,
                                    num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                                    batch=batch, label=arm)
            save_stack(Path(stack_dir) / f"{tag}_{arm}_seed{seed}.npz", result["images"], result["masks"])
            image = composed_image(sampler, inputs, result["images"])
            row[arm] = image_readouts(image, levels, regions, cfg, inputs["spacing"])
            row["batch_pairs"][arm] = batch
        out["seeds"][str(seed)] = row
        say(f"seed {seed}: " + ", ".join(f"{arm} core {row[arm]['core']:.4f}" for arm in arms))
    return out


# ------------------------------------------------------------------------------------------- calibration ----

def real_residual_contrast(arrays, *, ring_mm, min_voxels):
    """A training patient's real residual contrast in its own post-op units: f(median over ID 3) - f(median over the
    ``ring_mm`` ring around it, outside ID 3). None below ``min_voxels`` voxels of ID 3."""
    spacing = frame_spacing(arrays["frame_affine"])
    label = np.asarray(arrays["label"])
    valid = np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool)
    residual = (label == ENHANCING_ID) & valid
    if residual.sum() < min_voxels:
        return None
    ring = physical_dilation(residual, spacing, ring_mm) & (label != ENHANCING_ID) & valid
    if not ring.any():
        return None
    levels = post_levels(arrays)
    post = np.asarray(arrays["post_image"], np.float32)
    f_residual = float(to_f(np.median(post[residual]), levels))
    f_ring = float(to_f(np.median(post[ring]), levels))
    return {"contrast": f_residual - f_ring, "f_residual": f_residual, "f_ring": f_ring, "voxels": int(residual.sum())}


def real_bright_excess(arrays, *, slab_slices, stable_mm, z_min, min_far_voxels):
    """The bright excess of a training patient's real post-op scan on its own test slab (the largest pre-op core)."""
    spacing = frame_spacing(arrays["frame_affine"])
    pre_label = np.asarray(arrays["pre_label"])
    start, _ = choose_slab(pre_label, slab_slices)
    zs = slice(start, start + slab_slices)
    valid = (np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool))[zs]
    region = (core_mask(pre_label) | wall_region(pre_label, spacing))[zs] & valid
    far = stable_roi(np.asarray(arrays["pre_foreground"], bool), pre_label, spacing, stable_mm)[zs] & valid
    return bright_excess(np.asarray(arrays["post_image"], np.float32)[zs], region, far, z_min=z_min,
                         min_far_voxels=min_far_voxels)


def calibrate(arrays_by_patient, cfg):
    """Session 0's thresholds from training patients only: δ from the real residual contrast of the patients with
    a post-op ID 3, and the bright reference from the patients without one. Returns values without patient IDs."""
    cal, fb = cfg["calibration"], cfg["false_bright"]
    contrasts, excesses, na = [], [], 0
    for arrays in arrays_by_patient:
        if (np.asarray(arrays["label"]) == ENHANCING_ID).any():
            row = real_residual_contrast(arrays, ring_mm=cfg["ring_mm"], min_voxels=cal["residual_min_voxels"])
            if row is None:
                na += 1
            else:
                contrasts.append(row["contrast"])
        else:
            value = real_bright_excess(arrays, slab_slices=cfg["slab_slices"], stable_mm=fb["stable_mm"],
                                       z_min=fb["z_min"], min_far_voxels=fb["min_far_voxels"])
            if value is None:
                na += 1
            else:
                excesses.append(value)
    if not contrasts or not excesses:
        raise ValueError("The calibration needs patients with and without residual tumour")
    median = float(np.median(contrasts))
    return {"contrast": {"n": len(contrasts), "median": round(median, 6), "values": sorted(round(v, 6) for v in contrasts)},
            "delta": round(cal["delta_factor"] * median, 6),
            "bright_reference": {"n": len(excesses), "median": round(float(np.median(excesses)), 6),
                                 "values": sorted(round(v, 6) for v in excesses)},
            "na": na}


def calibration_values_sha256(cal):
    """SHA-256 of the calibration's value lists (rounded, sorted, no patient IDs), for the config's provenance."""
    import hashlib

    from .manifest import canonical_json

    values = {"contrast": cal["contrast"]["values"], "bright_reference": cal["bright_reference"]["values"]}
    return hashlib.sha256(canonical_json(values).encode("utf-8")).hexdigest()


def calibrate_exports(paths, cfg):
    """``calibrate`` over export files (``.npz``), loading one patient at a time."""
    def arrays():
        for path in paths:
            with np.load(path) as data:
                yield {key: data[key] for key in data.files}
    return calibrate(arrays(), cfg)


def calibration_matches(computed, frozen, tolerance=1e-4):
    """Problems between a recomputed calibration and the values frozen in the config; an empty list means it matches."""
    problems = []
    for key, path in (("delta", ("delta",)), ("contrast median", ("contrast", "median")),
                      ("bright median", ("bright_reference", "median"))):
        a, b = computed, frozen
        for part in path:
            a, b = a[part], b[part]
        if abs(a - b) > tolerance:
            problems.append(f"{key}: {a} against the frozen {b}")
    for key in ("contrast", "bright_reference"):
        if computed[key]["n"] != frozen[key]["n"]:
            problems.append(f"{key}: {computed[key]['n']} patients against the frozen {frozen[key]['n']}")
    return problems


# ---------------------------------------------------------------------------------- real residual sizes ----

def real_residual_share(arrays, *, min_voxels):
    """A training patient's real residual size on the pre-op frame: the post-op ID-3 volume (inside the post-op
    foreground and support) over the pre-op core volume (IDs 1 and 3), with both volumes and the number of
    26-connected residual components. None below ``min_voxels`` voxels of ID 3 or without a pre-op core."""
    spacing = frame_spacing(arrays["frame_affine"])
    voxel_ml = float(np.prod(spacing)) / 1000.0
    valid = np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool)
    residual = (np.asarray(arrays["label"]) == ENHANCING_ID) & valid
    core = core_mask(arrays["pre_label"])
    if residual.sum() < min_voxels or not core.any():
        return None
    components = int(ndimage.label(residual, structure=np.ones((3, 3, 3), bool))[1])
    return {"share": float(residual.sum() / core.sum()), "residual_ml": float(residual.sum()) * voxel_ml,
            "core_ml": float(core.sum()) * voxel_ml, "components": components}


def _spread(values, digits):
    values = sorted(float(v) for v in values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": round(values[0], digits), "median": round(float(np.median(values)), digits),
            "max": round(values[-1], digits), "values": [round(v, digits) for v in values]}


def residual_size_range(arrays_by_patient, *, min_voxels):
    """The real residual sizes of the training patients with a post-op ID 3, which bound the residual-share grid of
    session 0 v2: shares of the pre-op core, volumes and component counts, each sorted and without patient IDs; plus
    the pre-op core volume of every patient. Patients without an ID 3 are counted, not read further."""
    shares, residual_ml, components, cores, without, na = [], [], [], [], 0, 0
    for arrays in arrays_by_patient:
        core = core_mask(arrays["pre_label"])
        cores.append(float(core.sum()) * float(np.prod(frame_spacing(arrays["frame_affine"]))) / 1000.0)
        if not (np.asarray(arrays["label"]) == ENHANCING_ID).any():
            without += 1
            continue
        row = real_residual_share(arrays, min_voxels=min_voxels)
        if row is None:
            na += 1
            continue
        shares.append(row["share"])
        residual_ml.append(row["residual_ml"])
        components.append(row["components"])
    if not shares:
        raise ValueError("No training patient with a readable post-op residual")
    return {"with_residual": len(shares), "without_residual": without, "na": na,
            "share": _spread(shares, 6), "residual_ml": _spread(residual_ml, 4),
            "components": _spread(components, 0), "core_ml": _spread(cores, 3)}


def residual_size_exports(paths, *, min_voxels):
    """``residual_size_range`` over export files (``.npz``), loading one patient at a time."""
    def arrays():
        for path in paths:
            with np.load(path) as data:
                yield {key: data[key] for key in data.files}
    return residual_size_range(arrays(), min_voxels=min_voxels)


# --------------------------------------------------------------------------------------------- decisions ----

def _f(value, level):
    return None if value is None else float(to_f(value, (level["mu"], level["brain"])))


def patient_values(entry, level, seeds):
    """Per patient, the means over seeds of R - N at the pieces, R's absolute contrast, the control difference and
    B - A08 at the core (all in f units); None where a region is empty."""
    def mean(fn):
        values = [fn(entry["seeds"][str(s)]) for s in seeds]
        return None if any(v is None for v in values) else float(np.mean(values))

    def diff(a, ka, b, kb):
        return lambda row: (None if row[a][ka] is None or row[b][kb] is None
                            else _f(row[a][ka], level) - _f(row[b][kb], level))
    first = entry["seeds"][str(seeds[0])]
    has_cavity_arms = "A08" in first and "B" in first  # session 2 samples R and N only
    return {"rn": mean(diff("R", "pieces", "N", "pieces")), "abs_contrast": mean(diff("R", "pieces", "R", "ring")),
            "control": mean(diff("R", "control", "N", "control")),
            "cavity": mean(diff("B", "core", "A08", "core")) if has_cavity_arms else None,
            "n_pieces_f": mean(lambda row: _f(row["N"]["pieces"], level))}


def session_problems(record, seeds, cfg, arms=ARM_NAMES):
    """Why the session's decision is BLOCKED; an empty list means it can be computed."""
    problems = []
    expected = {str(s) for s in seeds}
    for label, entry in sorted(record["patients"].items()):
        if not entry["vae_check"]["pass"]:
            problems.append(f"{label}: the VAE check failed")
            continue
        if entry["pieces_voxels"] < cfg["min_piece_voxels"]:
            problems.append(f"{label}: {entry['pieces_voxels']} piece voxels inside the support")
        if set(entry["seeds"]) != expected:
            problems.append(f"{label}: the seeds differ from {sorted(expected)}")
            continue
        for seed, row in entry["seeds"].items():
            missing = [arm for arm in arms if arm not in row]
            if missing:
                problems.append(f"{label} seed {seed}: arm(s) {missing} missing")
            elif any(row[arm][key] is None or not np.isfinite(row[arm][key])
                     for arm in arms for key in ("core", "pieces")):
                problems.append(f"{label} seed {seed}: a core or piece value is missing or not finite")
    return problems


def replay_problems(record, test_record, tolerance):
    """Arm B against ``test_r1``'s K1 arm B: same held-out items, and every core median within ``tolerance``."""
    if record["items"] != test_record["items"]:
        return ["the held-out labels differ from test_r1's"], None
    problems, largest = [], 0.0
    reference = test_record["results"]["K1"]["patients"]
    for label, entry in sorted(record["patients"].items()):
        for seed, row in entry["seeds"].items():
            if seed not in reference[label]["seeds"]:
                problems.append(f"{label} seed {seed}: not in test_r1")
                continue
            gap = abs(row["B"]["core"] - reference[label]["seeds"][seed]["B"])
            largest = max(largest, gap)
            if gap > tolerance:
                problems.append(f"{label} seed {seed}: B differs from test_r1 by {gap:.4f}")
    return problems, largest


def _pooled(values_by_label, cohort_of, bootstrap):
    from .e_eval import _bootstrap_mean, _stratified

    labels = sorted(values_by_label)
    cohorts = sorted({cohort_of[label] for label in labels})
    by = lambda values, cohort: [values[label] for label in labels if cohort_of[label] == cohort]
    draws = _stratified(cohorts, by, values_by_label, bootstrap)
    return _bootstrap_mean({c: by(values_by_label, c) for c in cohorts}, draws)


def rn_decision(record, cfg, seeds, *, problems=()):
    """Session 0's primary rule (card): PASS, FAIL, INCONCLUSIVE or BLOCKED, with the numbers it used."""
    if problems:
        return {"decision": "BLOCKED", "reason": "; ".join(problems)}
    delta = cfg["calibration"]["delta"]
    rows = {label: patient_values(entry, entry["level"], seeds) for label, entry in record["patients"].items()}
    cohort_of = {label: entry["cohort"] for label, entry in record["patients"].items()}
    if any(row["rn"] is None for row in rows.values()):
        return {"decision": "BLOCKED", "reason": "a patient has no R - N value"}
    pooled, lower, upper = _pooled({l: r["rn"] for l, r in rows.items()}, cohort_of, cfg["bootstrap"])
    contrasts = [r["abs_contrast"] for r in rows.values() if r["abs_contrast"] is not None]
    abs_median = None if not contrasts else float(np.median(contrasts))
    controls = {l: r["control"] for l, r in rows.items() if r["control"] is not None}
    control = None if not controls else float(np.mean(list(controls.values())))
    localized = control is not None and abs(control) < cfg["rn_rule"]["control_max_fraction_of_delta"] * delta
    if lower > delta and abs_median is not None and abs_median >= delta and localized:
        decision = "PASS"
    elif upper < delta:
        decision = "FAIL"
    else:
        decision = "INCONCLUSIVE"
    return {"decision": decision, "delta": delta, "pooled_rn": pooled, "ci95": [lower, upper],
            "abs_contrast_median": abs_median, "control_mean": control, "control_patients": len(controls),
            "localized": localized, "n": len(rows),
            "per_patient": {l: dict(r, cohort=cohort_of[l]) for l, r in sorted(rows.items())}}


def gate1_reading(record, cfg, seeds):
    """Gate 1 (descriptive, for RQ3's diffusion arm): per statistic, |K1 - real| - |scaffold - real| pooled with the
    stratified bootstrap; "closer", "farther" or "not distinguishable"; then the card's PASS/FAIL/INCONCLUSIVE."""
    cohort_of = {label: entry["cohort"] for label, entry in record["patients"].items()}
    readings = {}
    for stat in GATE1_STATS:
        diffs = {}
        for label, entry in record["patients"].items():
            k1 = [entry["seeds"][str(s)]["A08"]["gate1"][stat] for s in seeds]
            real = entry["references"]["real"]["gate1"][stat]
            scaffold = entry["references"]["scaffold"]["gate1"][stat]
            if None in k1 or real is None or scaffold is None:
                continue
            diffs[label] = abs(float(np.mean(k1)) - real) - abs(scaffold - real)
        if len(diffs) < 2:
            readings[stat] = {"reading": "not available", "patients": len(diffs)}
            continue
        mean, lower, upper = _pooled(diffs, cohort_of, cfg["bootstrap"])
        reading = "closer" if upper < 0 else "farther" if lower > 0 else "not distinguishable"
        readings[stat] = {"reading": reading, "mean": mean, "ci95": [lower, upper], "patients": len(diffs)}
    marks = [r["reading"] for r in readings.values()]
    if "not available" in marks:
        gate = "INCONCLUSIVE"
    elif "farther" not in marks and "closer" in marks:
        gate = "PASS"
    elif "farther" in marks and "closer" not in marks:
        gate = "FAIL"
    else:
        gate = "INCONCLUSIVE"
    return {"gate": gate, "stats": readings}


def false_bright_reading(record, reference_values, cfg, seeds):
    """A08's bright excess (mean over seeds per patient) against the real no-residual reference, by the card."""
    fb = cfg["false_bright"]
    generated = []
    for entry in record["patients"].values():
        values = [entry["seeds"][str(s)]["A08"]["bright_excess"] for s in seeds]
        if None not in values:
            generated.append(float(np.mean(values)))
    if len(generated) < 2:
        return {"reading": "INCONCLUSIVE", "reason": "fewer than two patients with a bright excess"}
    comparison = compare_wall(reference_values, generated, resamples=cfg["bootstrap"]["resamples"],
                              seed=cfg["bootstrap"]["seed"])
    low, high = comparison["interval"]
    reading = "PASS" if high <= fb["margin"] else "FAIL" if low > fb["margin"] else "INCONCLUSIVE"
    scaffold = [entry["references"]["scaffold"]["bright_excess"] for entry in record["patients"].values()]
    out = dict(comparison)
    out["sign"] = out.pop("reading")  # compare_wall's own reading against 0, kept under another name
    out.update(reading=reading, margin=fb["margin"], generated_median=float(np.median(generated)),
               patients=len(generated), scaffold_median=None if None in scaffold else float(np.median(scaffold)))
    return out


def session_summary(record, cfg, seeds, test_record, reference_values):
    """Every session-0 decision of the card, in order: the blocks, the replay, the primary, Gate 1, the bright check."""
    problems = session_problems(record, seeds, cfg)
    replay, largest = replay_problems(record, test_record, cfg["replay_tolerance"]) if not problems else ([], None)
    primary = rn_decision(record, cfg, seeds, problems=problems + replay)
    out = {"blocks": problems, "replay": {"problems": replay, "largest_gap": largest}, "primary": primary}
    if primary["decision"] != "BLOCKED":
        out["gate1"] = gate1_reading(record, cfg, seeds)
        out["false_bright"] = false_bright_reading(record, reference_values, cfg, seeds)
        test_k1 = test_record["results"]["K1"]["patients"]
        ratios = {}
        for label, row in primary["per_patient"].items():
            level = record["patients"][label]["level"]
            hard = np.mean([_f(v["B"], level) - _f(v["A"], level) for v in test_k1[label]["seeds"].values()])
            ratios[label] = None if row["cavity"] is None or not hard else float(row["cavity"] / hard)
        out["cavity_at_08"] = {"mean_b_minus_a08": float(np.mean([r["cavity"] for r in primary["per_patient"].values()])),
                               "ratio_to_test_r1": ratios}
    return out


__all__ = ["ARMS", "ARM_NAMES", "GATE1_STATS", "add_soft_sources", "bright_excess", "calibrate", "calibration_matches",
           "composed_image", "false_bright_reading", "far_region", "gate1_reading", "gate1_stats", "image_readouts",
           "patient_values", "post_levels", "pre_levels", "real_bright_excess", "real_residual_contrast",
           "readout_regions", "real_residual_share", "replay_problems", "residual_size_exports", "residual_size_range",
           "rn_decision", "run_patient", "session_inputs", "session_problems", "session_summary", "soft_mask_latents",
           "to_f", "vae_check"]
