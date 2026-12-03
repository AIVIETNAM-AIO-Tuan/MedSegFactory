"""EXP-2026-014 evaluation: frozen readouts of saved units, denominators, statistics, the blinded review and the viewer.

Every number comes from saved files (``load_unit``), never from tensors in memory. Section numbers refer to the card
``experiments/registry/EXP-2026-014.md``.

- Unit readouts (9.2, 9.3): geometry and label validity, class-level containment with every satellite, the rET floor
  (NOT_DEMONSTRATED below 0.01 ml, never dropped), preservation outside F, roughness on the fixed pre-op ROI and the
  minimal post-op reference set at q = 1 (MAE/SSIM on EXP-2026-013's common core with its 5% rule; RHUH rET Dice).
- Pair readouts (9.2): T_plus = S1's ID-3 voxels on both images of a seed; the 3 mm ring; the fixed spillover ROI.
- Guards (9.3): seed-averaged log ratios H12/H11 per patient, stratified bootstrap; PASS / FAIL / INCONCLUSIVE as the
  card's Codex default 14 fixes them. S0 and S1 are guards; S2 and S3 report their ratios only.
- Primary (9.1, 9.5): PairValid from blinded review plus the automatic geometry and label checks; P_arm, DeltaP,
  stratified paired bootstrap (description only), b / c / ties and the exact discordance test.

Scenario outputs are synthetic; no readout here verifies rET histology. Records name patients by V/T labels only.
"""

import csv
import io
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import z_continuity as ZC
from .e_eval import _bootstrap_mean, _stratified
from .evaluation import roi_ssim
from .localized_wiring import masked_mae
from .manifest import write_once_json
from .pilot import load_stack
from .residual_test import to_f
from .scaffold_conditioning import STRUCTURE_26
from .working_grid import image_back

PASS, FAIL, INCONCLUSIVE, NA = "PASS", "FAIL", "INCONCLUSIVE", "NA"
NOT_DEMONSTRATED = "NOT_DEMONSTRATED"
SCENARIOS = {"S0": (1.0, 0), "S1": (1.0, 1), "S2": (0.65, 0), "S3": (1.32, 0)}
PRIMARY_SCENARIOS = ("S0", "S1")
ARMS = ("H11", "H12")
RUBRIC_ITEMS = ("anatomy", "cavity", "texture", "ret", "pair")
VETO_REASONS = ("inherited_source_signal", "new_internal_artifact", "composition_seam", "geometry_codec",
                "mask_without_pixels", "pixels_without_mask", "anatomy_distortion", "uncertain")
FORM_COLUMNS = ("code", "requested_scenario", "reader", "rubric_version", *RUBRIC_ITEMS, "veto", "veto_reason",
                "comment")


# --------------------------------------------------------------------------------------------- saved units ----

def load_unit(folder):
    """``(composed image, labels, validity, raw grid images, soft frame channels [L, 3, H, W])`` of a saved unit."""
    folder = Path(folder)
    with np.load(folder / "composed.npz") as data:
        image, labels, validity = data["image"].astype(np.float32), data["labels"], data["validity"].astype(bool)
    raw_images, _ = load_stack(folder / "raw.npz")
    with np.load(folder / "soft.npz") as data:
        soft = data["values"].astype(np.float32) / 65535.0
    return image, labels, validity, raw_images, soft


def voxel_ml(spacing):
    return float(np.prod(spacing)) / 1000.0


def class_readout(mask, envelope, field, spacing, *, floor_ml=None):
    """Volume, components and containment of one generated class against R (and F): class-level containment, every
    satellite's own containment, the worst one and what lies outside R and outside F (card 9.2, Codex default 10)."""
    mask, envelope, field = (np.asarray(a, bool) for a in (mask, envelope, field))
    v = voxel_ml(spacing)
    labels, count = ndimage.label(mask, structure=STRUCTURE_26)
    total = int(mask.sum())
    out = {"voxels": total, "ml": total * v, "components": int(count)}
    if not total:
        return dict(out, empty=True, containment=None, worst_component=None, largest_ml=0.0, satellites=[],
                    outside_r_ml=0.0, outside_r_components=0, outside_f_ml=0.0, outside_f_components=0,
                    demonstrated=False if floor_ml is not None else None)
    sizes = np.bincount(labels.ravel())[1:]
    inside = np.bincount(labels[envelope & mask].ravel(), minlength=count + 1)[1:]
    satellites = [{"ml": float(sizes[k]) * v, "containment": float(inside[k] / sizes[k])} for k in range(count)]
    outside_r, outside_f = mask & ~envelope, mask & ~field
    out.update(empty=False, containment=float((mask & envelope).sum() / total),
               worst_component=float(min(s["containment"] for s in satellites)), largest_ml=float(sizes.max()) * v,
               satellites=sorted(satellites, key=lambda s: -s["ml"]),
               outside_r_ml=float(outside_r.sum()) * v,
               outside_r_components=int(ndimage.label(outside_r, structure=STRUCTURE_26)[1]),
               outside_f_ml=float(outside_f.sum()) * v,
               outside_f_components=int(ndimage.label(outside_f, structure=STRUCTURE_26)[1]))
    if floor_ml is not None:
        out["demonstrated"] = bool(out["ml"] >= floor_ml)
    return out


def unit_readout(env, arrays, folder, scenario, *, cfg, meta=None):
    """Every single-volume readout of one saved unit, judged against the scenario's own envelope (card 9.2, 9.3).

    ``env`` is the patient's ``scaffold_conditioning.Envelopes``; an H11 S2/S3 record passes S0's folder here with
    its own scenario, so containment is scored against R_q of that scenario.
    """
    m = cfg["metrics"]
    q, flag = SCENARIOS[scenario]
    zs = env.zs
    image, labels, validity, raw_images, soft = load_unit(folder)
    frame_hw = env.support.shape[1:]
    expected = (env.slices,) + tuple(frame_hw)
    source = np.asarray(env.source, np.float32)[zs]
    out = {"scenario": scenario, "q": q, "flag": flag, "meta": meta or {}}
    technical = []
    if image.shape != expected or labels.shape != expected or validity.shape != expected:
        technical.append(f"shape {image.shape} / {labels.shape}, expected {expected}")
    if not np.isfinite(image).all():
        technical.append("non-finite composed voxels")
    ids = sorted(int(v) for v in np.unique(labels))
    if set(ids) - {0, 1, 2, 3}:
        technical.append(f"label IDs {ids}")
    if (labels[~validity] != 0).any():
        technical.append("labels outside U")
    if not np.array_equal(validity, env.coverage[zs]):
        technical.append("the validity mask differs from U")
    out["technical_problems"], out["label_ids"] = technical, ids
    if technical:
        out["technical_ok"] = False
        return out
    out["technical_ok"] = True
    envelope, field = env.envelopes[q][zs], env.field[zs]
    out["cavity"] = class_readout(labels == 1, envelope, field, env.spacing)
    out["ret"] = class_readout(labels == 3, envelope, field, env.spacing, floor_ml=m["ret_floor_ml"])
    out["id2_ml"] = float((labels == 2).sum()) * voxel_ml(env.spacing)
    weight = env.weight[zs]
    out["preserve_max"] = float(np.abs(image - source)[weight == 0].max()) if (weight == 0).any() else 0.0
    out["preserve_ok"] = bool(out["preserve_max"] <= m["preserve_tolerance"])
    raw_frame = image_back(raw_images, env.crop, frame_hw)
    outside = validity & env.support[zs] & ~field
    finite = np.isfinite(raw_frame)
    out["outside_f"] = {
        "voxels": int(outside.sum()),
        "raw_mae": masked_mae(raw_frame, source, outside & finite),
        "composed_mae": masked_mae(image, source, outside),
        "raw_ssim": roi_ssim(np.where(finite, raw_frame, np.nan), source, outside, validity & finite)[0]
        if outside.any() else None,
        "composed_ssim": roi_ssim(image, source, outside, validity)[0] if outside.any() else None}
    levels = env.levels
    f = to_f(image, levels)
    roi = env.guard_roi[zs]
    read = lambda voxels: ZC.absolute_readout(f, voxels, spacing=env.spacing, min_voxels=m["min_voxels"],
                                              yx_floor=m["yx_floor"])
    out["roughness"] = read(roi)
    out["flat_iqr"] = ZC.region_iqr(f, roi, min_voxels=m["min_voxels"])
    out["label_continuity"] = ZC.label_change(labels, roi, min_voxels=m["min_voxels"], yx_floor=m["yx_floor"])
    out["cavity_level"] = _median_iqr(f, labels == 1)
    out["soft_overlap"] = (meta or {}).get("soft_overlap")
    out["checks"] = unit_checks(out, cfg)
    return out


def _median_iqr(values, region):
    region = np.asarray(region, bool)
    if not region.any():
        return None
    v = np.asarray(values, np.float64)[region]
    return {"median": float(np.median(v)), "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
            "voxels": int(region.sum())}


def unit_checks(readout, cfg):
    """The automatic geometry and label checks a volume must pass to count in PairValid (card 9.1, 9.2)."""
    m = cfg["metrics"]
    if not readout.get("technical_ok"):
        return {"pass": False, "failed": ["technical"]}
    failed = []
    cav, ret = readout["cavity"], readout["ret"]
    if cav["empty"]:
        failed.append("cavity empty")
    elif cav["containment"] < m["containment"]:
        failed.append(f"cavity containment {cav['containment']:.3f}")
    if readout["flag"] == 1:
        if not ret["demonstrated"]:
            failed.append(f"rET {NOT_DEMONSTRATED} ({ret['ml']:.4f} ml)")
        elif ret["containment"] < m["containment"]:
            failed.append(f"rET containment {ret['containment']:.3f}")
    if not readout["preserve_ok"]:
        failed.append("composed differs from the source outside F")
    return {"pass": not failed, "failed": failed}


def futility_failure(readout):
    """Card 11 D4a: the pair lacks the requested cavity or rET, or is invalid (technical failure)."""
    if readout is None or not readout.get("technical_ok"):
        return "invalid"
    if readout["cavity"]["empty"]:
        return "cavity missing"
    if readout["flag"] == 1 and not readout["ret"]["demonstrated"]:
        return "rET missing"
    return None


# ------------------------------------------------------------------------------------------ pair readouts ----

def pair_readout(env, folder_s0, folder_s1, *, cfg):
    """S0 against S1 of one arm and seed (card 9.2): pixel evidence on T_plus (S1's ID-3 voxels) and the spillover
    ROI fixed before generation (answer 3). ``f`` uses the patient's frozen pre-op levels."""
    m = cfg["metrics"]
    image0, labels0, _, raw0, _ = load_unit(folder_s0)
    image1, labels1, validity, raw1, _ = load_unit(folder_s1)
    zs = env.zs
    f0, f1 = to_f(image0, env.levels), to_f(image1, env.levels)
    t_plus = labels1 == 3
    floor_voxels = int(math.ceil(m["ret_floor_ml"] / voxel_ml(env.spacing) - 1e-9))
    out = {"t_plus_voxels": int(t_plus.sum())}
    if out["t_plus_voxels"] < floor_voxels:
        out["pixel"] = {"status": NOT_DEMONSTRATED, "reason": f"T_plus has {out['t_plus_voxels']} voxels"}
    else:
        change = float(np.median(f1[t_plus] - f0[t_plus]))
        ring = (ZC_dilate(t_plus, env.spacing, m["ring_mm"]) & ~t_plus & ~(labels1 == 1) & validity
                & env.support[zs])
        pixel = {"median_change": change, "ring_voxels": int(ring.sum())}
        if ring.sum() < m["ring_min_voxels"]:
            pixel.update(contrast_s1=None, contrast_s0=None, ring_reason=f"{int(ring.sum())} ring voxels")
        else:
            pixel.update(contrast_s1=float(np.median(f1[t_plus]) - np.median(f1[ring])),
                         contrast_s0=float(np.median(f0[t_plus]) - np.median(f0[ring])), ring_reason=None)
        pixel["signal"] = bool(change >= m["pixel_change"] and pixel["contrast_s1"] is not None
                               and pixel["contrast_s1"] > 0)
        pixel["status"] = PASS if pixel["signal"] else FAIL
        out["pixel"] = pixel
    spill = env.spill[zs]
    n = int(spill.sum())
    frame_hw = env.support.shape[1:]
    if n < m["spillover"]["min_voxels"]:
        out["spillover"] = {"status": NA, "voxels": n, "reason": f"{n} voxels < {m['spillover']['min_voxels']}"}
    else:
        r0 = to_f(image_back(raw0, env.crop, frame_hw), env.levels)
        r1 = to_f(image_back(raw1, env.crop, frame_hw), env.levels)
        raw = np.abs(r1 - r0)[spill]
        composed = np.abs(f1 - f0)[spill]
        out["spillover"] = {"voxels": n, "raw_mean": float(raw.mean()), "raw_p95": float(np.percentile(raw, 95)),
                            "composed_mean": float(composed.mean()),
                            "composed_p95": float(np.percentile(composed, 95)),
                            "warning": bool(raw.mean() > m["spillover"]["warning"]), "status": "MEASURED"}
    return out


def ZC_dilate(mask, spacing, radius_mm):
    from .scaffold_conditioning import dilate_mm

    return dilate_mm(mask, spacing, radius_mm)


def reference_readout(env, arrays, folder, *, cohort, cfg, observed_flag):
    """Answer 4's minimal post-op reference set at q = 1 (descriptive, never a selection rule): MAE and SSIM against the
    real post-op image on EXP-2026-013's common core (NA when more than 5% of the core's interior lacks coverage or
    under 500 voxels); RHUH only: S1's rET Dice against the trusted ID-3 label when the visit is rET-positive and every
    labelled voxel lies inside U, and S0's ID-3 false-positive volume when it is negative."""
    m = cfg["metrics"]
    image, labels, validity, _, _ = load_unit(folder)
    zs = env.zs
    post = np.asarray(arrays["post_image"], np.float32)[zs]
    support = reference_support(env, arrays, validity, cfg)
    voxels, usable = support["voxels"], support["usable"]
    out = {"roi_voxels": support["roi_voxels"], "missing_coverage": support["missing_coverage"],
           "observed_flag": observed_flag}
    if support["na_reason"]:
        out.update(mae=None, ssim=None, na_reason=support["na_reason"])
    else:
        valid = usable & np.isfinite(post) & np.isfinite(image)
        out.update(mae=masked_mae(image, post, voxels), ssim=roi_ssim(image, post, voxels, valid)[0], na_reason=None)
    if cohort == "RHUH":
        real = np.asarray(arrays["label"])[zs] == 3
        real_all = int((np.asarray(arrays["label"]) == 3).sum())
        generated = labels == 3
        if observed_flag:
            if not ret_dice_supported(arrays, env, validity):
                out["ret_dice"] = None
                out["ret_dice_reason"] = "real rET outside the generated slices or U"
            else:
                denominator = int(real.sum() + generated.sum())
                out["ret_dice"] = 2.0 * float((real & generated).sum()) / denominator if denominator else None
                out["ret_dice_reason"] = None
            out["real_ret_ml"] = real_all * voxel_ml(env.spacing)
        else:
            out["ret_fp_ml"] = float(generated.sum()) * voxel_ml(env.spacing)
            out["ret_fp_components"] = int(ndimage.label(generated, structure=STRUCTURE_26)[1])
    return out


def reference_support(env, arrays, validity, cfg):
    """The voxels of the q = 1 reference readout (EXP-2026-013's common core): the interior of K inside the validity
    mask, the brain support and the real post-op foreground and support, over the generated slices. NA when under
    ``min_voxels`` or when more than ``max_missing_coverage`` of K's interior is missing. D0 calls it with U before any
    generation (the prospective eligibility); a unit's readout with its saved validity, which equals U."""
    m = cfg["metrics"]
    zs = env.zs
    usable = (np.asarray(validity, bool) & env.support[zs] & np.asarray(arrays["post_foreground"], bool)[zs]
              & np.asarray(arrays["post_support"], bool)[zs])
    core = env.core[zs]
    voxels = ZC.interior(core & usable)
    intended = int(ZC.interior(core).sum())
    missing = 1.0 - int(voxels.sum()) / intended if intended else 1.0
    reason = None
    if voxels.sum() < m["min_voxels"] or missing > m["max_missing_coverage"]:
        reason = f"{int(voxels.sum())} voxels, {missing:.3f} missing coverage"
    return {"voxels": voxels, "usable": usable, "roi_voxels": int(voxels.sum()), "missing_coverage": missing,
            "na_reason": reason}


def ret_dice_supported(arrays, env, validity):
    """RHUH rET Dice needs every trusted ID-3 voxel of the visit inside the generated slices and U."""
    label = np.asarray(arrays["label"])
    real = label[env.zs] == 3
    return int(real.sum()) == int((label == 3).sum()) and not (real & ~np.asarray(validity, bool)).any()


def soft_overlap(soft_grid, labels_grid, valid_grid, threshold=0.5):
    """Card 9.2's soft-channel readout on the working grid, inside the valid crop pixels: pixels where two or more
    class channels exceed the codec threshold, and per class the pixels above the threshold that the codec's argmax
    gave to another ID (codec conflicts). ``soft_grid`` [L, 3, H, W] in [0, 1] (IDs 1, 2, 3)."""
    soft = np.asarray(soft_grid, np.float32)
    valid = np.asarray(valid_grid, bool)
    above = soft > threshold
    labels = np.asarray(labels_grid)
    out = {"pixels": int(valid.sum()), "two_or_more_above": int((above.sum(axis=1) >= 2)[valid].sum()),
           "hidden": {}}
    for k, class_id in enumerate((1, 2, 3)):
        out["hidden"][str(class_id)] = int((above[:, k] & (labels != class_id))[valid].sum())
    return out


def diversity(env, folders, *, cfg):
    """Codex default 13: the mean over valid F (inside U and the brain support) of the across-seed sample variance
    (ddof 1) of f(composed) and of f(raw), unit f^2; one value per patient x scenario x arm. None below two seeds."""
    if len(folders) < 2:
        return None
    zs = env.zs
    region = env.field[zs] & env.coverage[zs] & env.support[zs]
    frame_hw = env.support.shape[1:]
    composed, raw = [], []
    for folder in folders:
        image, _, _, raw_images, _ = load_unit(folder)
        composed.append(to_f(image, env.levels)[region])
        raw.append(to_f(image_back(raw_images, env.crop, frame_hw), env.levels)[region])
    return {"seeds": len(folders), "voxels": int(region.sum()),
            "composed": float(np.var(np.stack(composed), axis=0, ddof=1).mean()),
            "raw": float(np.nanmean(np.var(np.stack(raw), axis=0, ddof=1)))}


# --------------------------------------------------------------------------------------------- statistics ----

def guard_pool(values, cohort_of, cfg):
    """Seed-averaged log ratios per patient -> pooled ratio and its stratified-bootstrap CI (card 9.3.2). Needs at
    least ``min_eligible`` patients from both cohorts; otherwise None (the guard is then INCONCLUSIVE)."""
    from .z_consistency import pooled

    boot = cfg["bootstrap"]
    pool = pooled(values, cohort_of, boot, min_n=cfg["dev"]["min_eligible"], both_cohorts=True)
    if pool is None:
        return None
    return dict(pool, ratio=math.exp(pool["mean"]), ratio_ci95=[math.exp(v) for v in pool["ci95"]])


def judge_upper(pool, limit):
    """z roughness (Codex default 14): PASS when the upper CI is at most ``limit``, FAIL when the lower CI exceeds it,
    else INCONCLUSIVE; no pool is INCONCLUSIVE. INCONCLUSIVE blocks promotion but is not measured harm."""
    if pool is None:
        return INCONCLUSIVE
    low, high = pool["ratio_ci95"]
    return PASS if high <= limit else FAIL if low > limit else INCONCLUSIVE


def judge_lower(pool, limit):
    """In-plane texture: PASS when the lower CI is at least ``limit``, FAIL when the upper CI is below it."""
    if pool is None:
        return INCONCLUSIVE
    low, high = pool["ratio_ci95"]
    return PASS if low >= limit else FAIL if high < limit else INCONCLUSIVE


def log_ratio_by_patient(rows, scenario, key, seeds, eligible):
    """``{label: mean over seeds of log r(H12) - log r(H11)}`` for one scenario and roughness key (``z`` or ``yx``);
    None when a seed is missing or a value is not positive."""
    out = {}
    for label in eligible:
        values = []
        for seed in seeds:
            a = (rows.get(("H12", label, scenario, seed)) or {}).get("roughness")
            b = (rows.get(("H11", label, scenario, seed)) or {}).get("roughness")
            if a is None or b is None or not a[key] > 0 or not b[key] > 0:
                values = None
                break
            values.append(math.log(a[key]) - math.log(b[key]))
        out[label] = None if values is None else float(np.mean(values))
    return out


def guards(rows, eligible, cohort_of, seeds, cfg, *, scenarios=PRIMARY_SCENARIOS):
    """Card 9.3.2 for each scenario: z ratio (upper CI <= 1.10) and in-plane ratio (lower CI >= 0.90), with the
    statuses of Codex default 14. ``scenarios`` defaults to the guards S0 and S1; S2 and S3 are read the same way
    but only reported."""
    g = cfg["guards"]
    out = {}
    for scenario in scenarios:
        z = guard_pool(log_ratio_by_patient(rows, scenario, "z", seeds, eligible), cohort_of, cfg)
        yx = guard_pool(log_ratio_by_patient(rows, scenario, "yx", seeds, eligible), cohort_of, cfg)
        out[scenario] = {"z": {"pool": z, "status": judge_upper(z, g["z_ratio_upper"])},
                         "yx": {"pool": yx, "status": judge_lower(yx, g["yx_ratio_lower"])}}
    return out


def pair_valid_stats(pair_valid, cohort_of, cfg):
    """Card 9.1 and 9.5: ``pair_valid`` is ``{label: {"H11": 0/1, "H12": 0/1}}`` over the primary denominator.

    Returns P_arm, DeltaP, the stratified paired bootstrap (same patient indices for both arms; description only),
    b (H12 pass, H11 fail), c (the reverse), ties, the exact two-sided discordance test and the exact 95% CI of the
    win probability among discordant pairs (not a CI of DeltaP).
    """
    from scipy.stats import binomtest

    labels = sorted(pair_valid)
    n = len(labels)
    if not n:
        return None
    h11 = {k: int(pair_valid[k]["H11"]) for k in labels}
    h12 = {k: int(pair_valid[k]["H12"]) for k in labels}
    delta = {k: h12[k] - h11[k] for k in labels}
    out = {"n": n, "P_H11": sum(h11.values()) / n, "P_H12": sum(h12.values()) / n,
           "delta_p": sum(delta.values()) / n,
           "b": sum(1 for k in labels if h12[k] and not h11[k]), "c": sum(1 for k in labels if h11[k] and not h12[k]),
           "table": {k: {"H11": h11[k], "H12": h12[k], "cohort": cohort_of[k]} for k in labels}}
    out["ties"] = n - out["b"] - out["c"]
    cohorts = sorted({cohort_of[k] for k in labels})
    by = lambda values, cohort: [values[k] for k in labels if cohort_of[k] == cohort]
    draws = _stratified(cohorts, by, delta, cfg["bootstrap"])
    _, low, high = _bootstrap_mean({c: by(delta, c) for c in cohorts}, draws)
    out["bootstrap_ci95"] = [low, high]
    discordant = out["b"] + out["c"]
    if discordant == 0:
        out.update(exact_p=1.0, win_probability_ci95=None)
    else:
        test = binomtest(out["b"], discordant, p=0.5, alternative="two-sided")
        ci = test.proportion_ci(confidence_level=0.95, method="exact")
        out.update(exact_p=float(test.pvalue), win_probability_ci95=[float(ci.low), float(ci.high)])
    p = cfg["primary"]
    out["targets"] = {"delta_p": bool(out["delta_p"] >= p["delta_p_min"]), "ci_lower": bool(low > 0),
                      "p_h12": bool(out["P_H12"] >= p["p_h12_min"]), "exact_p": bool(out["exact_p"] <= p["alpha"])}
    return out


# ------------------------------------------------------------------------------------------------ review ----

def review_records(labels, scenarios=SCENARIOS):
    """Every review record ``(label, arm, scenario)``: primary (S0, S1) and q-extreme (S2, S3) for both arms."""
    return [(label, arm, s) for label in sorted(labels) for arm in ARMS for s in scenarios]


def assign_codes(records, seed):
    """Blinded codes fixed before any export (card 9.1): primary records P01.. and q-extreme records X01.., each set
    in its own random order from ``seed``. Returns ``{code: record}``."""
    rng = np.random.default_rng(int(seed))
    out = {}
    for prefix, chosen in (("P", PRIMARY_SCENARIOS), ("X", ("S2", "S3"))):
        part = sorted(r for r in records if r[2] in chosen)
        for number, index in enumerate(rng.permutation(len(part)), start=1):
            out[f"{prefix}{number:02d}"] = part[int(index)]
    return out


def requested_text(scenario):
    q, flag = SCENARIOS[scenario]
    return f"envelope q={q:g} (file envelope.nii.gz); residual enhancing tumor requested: {'present' if flag else 'absent'}"


def write_nifti(path, volume, affine, dtype):
    """One NIfTI in the export frame ([Z, Y, X] arrays stored as (X, Y, Z)), with an empty description."""
    import nibabel as nib

    image = nib.Nifti1Image(np.transpose(np.asarray(volume, dtype), (2, 1, 0)), np.asarray(affine, float))
    image.header["descrip"] = b""
    image.header["db_name"] = b""
    image.header["aux_file"] = b""
    nib.save(image, str(path))


def export_review(items, folder, *, codes, rubric_version, include_rhuh, rights_basis):
    """The reader package (card 9.1, 12): per code ``pre_t1ce``, ``envelope``, ``mri``, ``labels`` and ``validity``
    NIfTI files, one CSV form per set (primary first, then q-extreme); the key and the export record stay outside
    ``folder/package``. ``items[(label, arm, scenario)]`` gives ``{"cohort", "pre", "envelope", "mri", "labels",
    "validity", "affine"}``. RHUH records are exported only with ``include_rhuh`` and a written ``rights_basis``;
    otherwise they are listed as NOT_EXPORTED."""
    folder = Path(folder)
    if include_rhuh and not str(rights_basis or "").strip():
        raise ValueError("include_rhuh needs the written basis of the right to share RHUH-derived volumes")
    package = folder / "package"
    package.mkdir(parents=True, exist_ok=False)
    exported, skipped = {}, {}
    forms = {"primary": [], "qextreme": []}
    for code in sorted(codes):
        record = tuple(codes[code])
        item = items[record]
        if item["cohort"] == "RHUH" and not include_rhuh:
            skipped[code] = "NOT_EXPORTED: include_rhuh is False"
            continue
        target = package / code
        target.mkdir()
        affine = item["affine"]
        write_nifti(target / "pre_t1ce.nii.gz", item["pre"], affine, np.float32)
        write_nifti(target / "envelope.nii.gz", item["envelope"], affine, np.uint8)
        write_nifti(target / "mri.nii.gz", item["mri"], affine, np.float32)
        write_nifti(target / "labels.nii.gz", item["labels"], affine, np.uint8)
        write_nifti(target / "validity.nii.gz", item["validity"], affine, np.uint8)
        exported[code] = record
        forms["primary" if code.startswith("P") else "qextreme"].append(
            {"code": code, "requested_scenario": requested_text(record[2]), "rubric_version": rubric_version})
    for name, rows in forms.items():
        with open(package / f"form_{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FORM_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({c: row.get(c, "") for c in FORM_COLUMNS})
    key = {code: list(codes[code]) for code in sorted(codes)}
    write_once_json(folder / "key.json", key)
    record = {"exported": sorted(exported), "not_exported": skipped, "include_rhuh": bool(include_rhuh),
              "rights_basis": rights_basis if include_rhuh else None, "rubric_version": rubric_version,
              "order": "primary set first (P codes), then the q-extreme set (X codes)"}
    write_once_json(folder / "export.json", record)
    return record


def check_package(folder, codes):
    """Codex review of the deliverable: no file name or NIfTI description in the package carries a patient, arm, run
    or scenario name. Returns the problems found (empty when clean)."""
    import nibabel as nib

    problems = []
    words = {w.lower() for record in codes.values() for w in (record[0], record[1])} | {"h11", "h12", "rhuh",
                                                                                          "lumiere"}
    for path in sorted(Path(folder, "package").rglob("*")):
        lowered = path.name.lower()
        if any(w in lowered for w in words):
            problems.append(f"{path.name}: names a hidden field")
        if path.suffix == ".gz":
            header = nib.load(str(path)).header
            for field in ("descrip", "db_name", "aux_file", "intent_name"):
                if bytes(header[field]).strip(b"\x00 "):
                    problems.append(f"{path.name}: header field {field} is not empty")
    return problems


def read_form(path, *, codes, rubric_version):
    """One returned CSV of one reader, checked (Codex review of the deliverable): known codes, one reader, the frozen
    rubric version, no duplicate or missing code of the set, scores in {0, 1, 2, 3, U}, veto yes/no with a reason code
    when yes. A missing score is never filled in. Returns ``(reader, {code: row})``."""
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError(f"{path}: empty form")
    readers = {r["reader"].strip() for r in rows}
    if len(readers) != 1 or "" in readers:
        raise ValueError(f"{path}: one reader per form, got {sorted(readers)}")
    out = {}
    for row in rows:
        code = row["code"].strip()
        if code not in codes:
            raise ValueError(f"{path}: unknown code {code}")
        if code in out:
            raise ValueError(f"{path}: {code} appears twice")
        if row["rubric_version"].strip() != rubric_version:
            raise ValueError(f"{path}: {code} uses rubric {row['rubric_version']!r}, frozen {rubric_version!r}")
        scores = {}
        for item in RUBRIC_ITEMS:
            value = row[item].strip().upper()
            if value not in ("0", "1", "2", "3", "U"):
                raise ValueError(f"{path}: {code} {item} = {row[item]!r} (0-3 or U)")
            scores[item] = value
        veto = row["veto"].strip().lower()
        if veto not in ("yes", "no"):
            raise ValueError(f"{path}: {code} veto must be yes or no")
        reasons = [r.strip() for r in row["veto_reason"].split(";") if r.strip()]
        if veto == "yes" and (not reasons or set(reasons) - set(VETO_REASONS)):
            raise ValueError(f"{path}: {code} veto reasons {reasons} (allowed {VETO_REASONS})")
        out[code] = {"scores": scores, "veto": veto == "yes", "veto_reasons": reasons,
                     "comment": row.get("comment", "")}
    prefixes = {c[0] for c in out}
    expected = {c for c in codes if c[0] in prefixes}
    missing = sorted(expected - set(out))
    if missing:
        raise ValueError(f"{path}: {len(missing)} code(s) of this set are missing: {missing[:5]}")
    return readers.pop(), out


def volume_pass(row):
    """A volume passes the rubric when every item is 2 or 3 (no U) and there is no veto."""
    return (not row["veto"]) and all(v in ("2", "3") for v in row["scores"].values())


def pair_valid_table(codes, forms, auto_checks, labels, exported):
    """PairValid per patient and arm (card 9.1). ``forms``: ``{reader: {code: row}}``; ``auto_checks[(label, arm,
    scenario)]``: the unit's automatic checks. Per reader, PairValid = 1 when S0 and S1 both pass the rubric and the
    automatic checks; the conservative primary needs every reader to agree on 1 (disagreement or U gives 0). Patients
    without an exported or read record are NOT_REVIEWED, never 0."""
    by_record = {tuple(v): c for c, v in codes.items()}
    readers = sorted(forms)
    table, per_reader = {}, {r: {} for r in readers}
    for label in sorted(labels):
        for arm in ARMS:
            keys = [(label, arm, s) for s in PRIMARY_SCENARIOS]
            codes_needed = [by_record[k] for k in keys]
            if not readers or not all(c in exported for c in codes_needed) or not all(
                    all(c in forms[r] for c in codes_needed) for r in readers):
                table.setdefault(label, {})[arm] = None
                continue
            auto = all(auto_checks.get(k, {}).get("pass", False) for k in keys)
            for r in readers:
                per_reader[r].setdefault(label, {})[arm] = int(auto and all(volume_pass(forms[r][c])
                                                                         for c in codes_needed))
            table.setdefault(label, {})[arm] = int(all(per_reader[r][label][arm] for r in readers))
    return table, per_reader


def agreement(per_reader):
    """Raw agreement and Cohen's kappa of two readers' PairValid over the patient-arm pairs both read."""
    if len(per_reader) != 2:
        return None
    a, b = (per_reader[r] for r in sorted(per_reader))
    pairs = [(a[l][arm], b[l][arm]) for l in a for arm in a[l] if l in b and arm in b[l]]
    if not pairs:
        return None
    x, y = np.array(pairs).T
    observed = float((x == y).mean())
    expected = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    kappa = None if expected >= 1.0 else (observed - expected) / (1.0 - expected)
    return {"pairs": len(pairs), "raw_agreement": observed, "kappa": kappa}


def review_status(forms, table):
    reviewed = [k for k, v in table.items() if all(x is not None for x in v.values())]
    if not forms:
        return "NOT_REVIEWED", reviewed
    return ("CONSERVATIVE_TWO_READERS" if len(forms) >= 2 else "PROVISIONAL_ONE_READER"), reviewed


# ------------------------------------------------------------------------------------------------ decision ----

def propose_decision(c):
    """Card 14 with Codex default 19: every criterion with its status and a proposed label; NA or NOT_REVIEWED of a
    required endpoint never passes. ITERATE and "only copies labels" need documented human image review and are left
    to the researcher (``needs_human``). ``c`` holds the criteria the report collected."""
    criteria = []
    add = lambda name, status, detail=None: criteria.append({"criterion": name, "status": status, "detail": detail})
    stops = {"crop": "CROP_FIX_REQUIRED (implementation; fix before any GPU work)", "data": "STOP_DATA",
             "representation": "STOP_REPRESENTATION", "safety": "STOP_SAFETY"}
    for name, label in stops.items():
        if c.get(f"stop_{name}"):
            add(f"stop_{name}", FAIL, c[f"stop_{name}"])
            return {"proposed": label, "criteria": criteria, "needs_human": ["ITERATE", "only copies labels"]}
    if c.get("futility"):
        add("d4a_futility", FAIL, c["futility"])
    add("sdf_response", PASS if c.get("sdf_response") else FAIL if c.get("sdf_response") is False else NA)
    add("hard_fail", FAIL if c.get("hard_fail") else PASS, c.get("hard_fail"))
    for scenario, guard in (c.get("guards") or {}).items():
        for key in ("z", "yx"):
            add(f"guard_{scenario}_{key}", guard[key]["status"], guard[key]["pool"] and guard[key]["pool"]["ratio_ci95"])
    review = c.get("review_status", "NOT_REVIEWED")
    add("review", review)
    runs = c.get("primary") or []
    for k, run in enumerate(runs):
        if run is None:
            add(f"primary_run{k + 1}", NA)
            continue
        for name, ok in run["targets"].items():
            add(f"primary_run{k + 1}_{name}", PASS if ok else FAIL, run.get(name))
    veto = c.get("safety_veto")
    add("safety_veto", FAIL if veto else PASS if veto is False else NA)
    guards_pass = bool(c.get("guards")) and all(g[k]["status"] == PASS for g in c["guards"].values() for k in g)
    out = lambda label: {"proposed": label, "criteria": criteria, "needs_human": ["ITERATE", "only copies labels"]}
    if c.get("sdf_response") is False:
        return out("NO_GAIN / REJECT_MECHANISM")
    if c.get("futility"):
        return out("NO_GAIN / REJECT_MECHANISM")
    if review == "NOT_REVIEWED" or not runs or runs[0] is None:
        return out("ENGINEERING_CONTROL_ONLY" if c.get("sdf_response") and not c.get("hard_fail") else "INCONCLUSIVE")
    first = runs[0]
    if first["delta_p"] <= 0:
        return out("NO_GAIN / REJECT_MECHANISM")
    point = first["targets"]["delta_p"] and first["targets"]["p_h12"]
    if not point:
        return out("ENGINEERING_CONTROL_ONLY")
    replicated = len(runs) > 1 and runs[1] is not None
    safe = veto is False and not c.get("hard_fail")
    if (replicated and safe and guards_pass and review == "CONSERVATIVE_TWO_READERS"
            and all(r["targets"]["delta_p"] and r["targets"]["ci_lower"] and r["targets"]["p_h12"]
                    and r["targets"]["exact_p"] for r in runs)):
        return out("PROMOTE_RESEARCH_CONDITIONING")
    if replicated and safe and runs[1]["delta_p"] > 0:
        return out("PROMISING_DEV_SIGNAL")
    return out("INCONCLUSIVE")
