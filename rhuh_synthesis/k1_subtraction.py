"""EXP-2026-023 C1 (card ``experiments/registry/EXP-2026-023.md``, "QC tín hiệu và phép trừ"): signed subtraction
maps of one donor pair on the export frame and their quantitative screening. CPU only, donor side only.

Inputs are volumes already on the 1-mm export frame, ``[Z, Y, X]``: ``{"pre_t1ce", "post_t1ce", "pre_t1", "post_t1"}``
each ``(image float32, foreground bool)`` as ``core_signal.sequences_in_frame`` returns them (POST moved by the
export's rigid matrix, PRE copied), plus the export's ``pre_label``, ``pre_foreground`` and ``post_support``.

- ``geometry_valid``: the common support of the mode's sequences: every sequence's foreground and finite voxels,
  the export's PRE foreground and the POST support. ``"sub"`` (R_sub) adds both T1 and is the stricter support.
  The RHUH export ontology has no ignore label (IDs 0..3), so nothing else is removed.
- ``N``: ``geometry_valid`` voxels more than 20 mm from T (T = PRE IDs 1, 2, 3, the verified PRE tumour classes with
  ID 2, card 022 B1.2) and more than 3 mm from the edge of ``geometry_valid`` (the frame border counts as outside).
  A pair with ``|N| < 10,000`` or a raw MAD ``<= 1e-6`` in any of its sequences is excluded before the bank.
- ``z(x) = (x - median_N(x)) / (1.4826 MAD_N(x))`` per sequence (the raw MAD is the one compared with 1e-6). z is
  kept unclipped for QC.
- ``D_time = z(POST T1ce) - z(PRE T1ce)``; ``S_pre``, ``S_post = z(T1ce) - z(T1)`` within a visit;
  ``D_enh = S_post - S_pre`` (exploratory only). Maps are NaN outside ``signal_valid`` (``geometry_valid`` when every
  normalisation passed, else empty): a zero difference never stands for a missing image. ``signed_parts`` keeps the
  positive and the negative part; ``vae_difference_input`` sets the outside to the neutral 0 before
  ``0.5 + clip(D, -6, 6) / 12`` and returns the pooling mask that leaves it out (card C2.2).
- Screening on N: NCC of the two T1ce and median ``|D_time|`` (R_ce); NCC of T1 and T1ce and median ``|S|`` in each
  visit (R_sub). ``SCREEN_RULE`` holds the card's *proposed* screening numbers, recorded as such, not validated
  thresholds. Overlay checks on three planes (double edges, polarity, midline, ventricle borders, motion) need a human
  reader and are written ``pending``; a pair is never bank-eligible on numbers alone.

Never used as an ID3 label, a voxel target weight, a deformation map or evidence for pieces below 3 mm. Missing
sequences block only the branch that needs them; no image is ever replaced by zeros. The query path never calls this
module (a query has no POST at inference). Nothing here names a patient.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

MAD_SCALE = 1.4826
REFERENCE = {"far_from_t_mm": 20.0, "support_edge_mm": 3.0, "min_voxels": 10_000, "mad_min": 1e-6}
SCREEN_RULE = {"status": "card r1 proposed screening rule, not a validated threshold",
               "t1ce_ncc_min": 0.70, "median_abs_d_time_max": 1.0,
               "t1_t1ce_ncc_min": 0.70, "median_abs_s_max": 1.0}
VAE_CLIP = 6.0
TUMOUR_IDS = (1, 2, 3)
OVERLAY_CHECKS = ("double_edges", "polarity", "midline", "ventricle_borders", "motion")
MODES = {"ce": ("pre_t1ce", "post_t1ce"), "sub": ("pre_t1ce", "post_t1ce", "pre_t1", "post_t1")}
HISTOGRAM_EDGES = tuple(float(x) for x in np.arange(-6.0, 6.0 + 0.25, 0.5))
NCC_MIN_SD = 1e-12


def tumour_mask(pre_label):
    """T: the PRE tumour classes, IDs 1, 2 and 3 (edema included)."""
    return np.isin(np.asarray(pre_label), TUMOUR_IDS)


def reference_region(support, tumour, spacing, *, far_mm=REFERENCE["far_from_t_mm"],
                     edge_mm=REFERENCE["support_edge_mm"]):
    """``(N, record)``: support voxels more than ``far_mm`` from T and more than ``edge_mm`` from the support edge."""
    support = np.asarray(support, bool)
    tumour = np.asarray(tumour, bool)
    if support.shape != tumour.shape or support.ndim != 3:
        raise ValueError("support and T must share one [Z, Y, X] frame")
    if tumour.any():
        far = ndimage.distance_transform_edt(~tumour, sampling=spacing) > float(far_mm)
    else:
        far = np.ones(support.shape, bool)
    padded = np.pad(support, 1, constant_values=False)
    inner = ndimage.distance_transform_edt(padded, sampling=spacing)[1:-1, 1:-1, 1:-1] > float(edge_mm)
    region = support & far & inner
    return region, {"voxels": int(region.sum()), "support_voxels": int(support.sum()), "t_voxels": int(tumour.sum()),
                    "t_empty": bool(not tumour.any()), "far_from_t_mm": float(far_mm),
                    "support_edge_mm": float(edge_mm)}


def robust_z(image, region, *, min_voxels=REFERENCE["min_voxels"], mad_min=REFERENCE["mad_min"]):
    """``(z float32 on the whole frame or None, statistics, reason)``; reason is empty when z is valid."""
    image = np.asarray(image, np.float32)
    values = image[np.asarray(region, bool)].astype(np.float64)
    stats = {"voxels": int(values.size)}
    if values.size < min_voxels:
        return None, stats, "N_TOO_SMALL"
    if not np.isfinite(values).all():
        return None, stats, "NONFINITE_IN_N"
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    stats.update(median=median, mad=mad, robust_sd=MAD_SCALE * mad)
    if mad <= mad_min:
        return None, stats, "MAD_AT_OR_BELOW_FLOOR"
    z = ((image.astype(np.float64) - median) / (MAD_SCALE * mad)).astype(np.float32)
    return z, stats, ""


def ncc(a, b, region):
    """``(normalised cross-correlation on region, reason)``; None with a reason when a side has no variance."""
    region = np.asarray(region, bool)
    x = np.asarray(a, np.float64)[region]
    y = np.asarray(b, np.float64)[region]
    if x.size < 2:
        return None, "NCC_EMPTY"
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None, "NCC_NONFINITE"
    x = x - x.mean()
    y = y - y.mean()
    sx, sy = float(np.sqrt(np.mean(x * x))), float(np.sqrt(np.mean(y * y)))
    if sx <= NCC_MIN_SD or sy <= NCC_MIN_SD:
        return None, "NCC_NO_VARIANCE"
    return float(np.mean(x * y) / (sx * sy)), ""


def signed_parts(d):
    """``(positive, negative)`` parts of a signed map; NaN (outside its valid region) stays NaN in both."""
    d = np.asarray(d, np.float32)
    missing = np.isnan(d)
    positive = np.where(missing, np.nan, np.maximum(d, 0.0)).astype(np.float32)
    negative = np.where(missing, np.nan, np.maximum(-d, 0.0)).astype(np.float32)
    return positive, negative


def vae_difference_input(d, valid, *, clip=VAE_CLIP):
    """``(input in [0, 1], pooling mask, saturation fraction)``: outside ``valid`` the difference is set to the
    neutral 0 before ``0.5 + clip(D, -6, 6) / 12`` and left out of pooling; saturation is over ``valid``."""
    valid = np.asarray(valid, bool)
    d = np.asarray(d, np.float64)
    inside = np.where(valid, d, 0.0)
    if not np.isfinite(inside).all():
        raise ValueError("The difference is not finite inside its valid region")
    mapped = (0.5 + np.clip(inside, -clip, clip) / (2.0 * clip)).astype(np.float32)
    return mapped, valid.copy(), saturation_fraction(d, valid, clip=clip)


def saturation_fraction(d, region, *, clip=VAE_CLIP):
    """Share of ``region`` voxels with ``|D| > clip`` (the values the VAE mapping saturates); None when empty."""
    region = np.asarray(region, bool)
    values = np.asarray(d, np.float64)[region]
    if not values.size:
        return None
    return float(np.mean(np.abs(values) > clip))


def _histogram(values):
    counts, _ = np.histogram(values, bins=np.asarray(HISTOGRAM_EDGES))
    return {"edges": list(HISTOGRAM_EDGES), "counts": [int(c) for c in counts],
            "below": int(np.sum(values < HISTOGRAM_EDGES[0])), "above": int(np.sum(values > HISTOGRAM_EDGES[-1]))}


def _median_abs(d, region):
    values = np.asarray(d, np.float64)[region]
    return float(np.median(np.abs(values))) if values.size else None


def _check(value, *, at_least=None, at_most=None):
    if value is None:
        return "na"
    if at_least is not None:
        return "pass" if value >= at_least else "fail"
    return "pass" if value <= at_most else "fail"


def common_support(volumes, keys, pre_foreground, post_support):
    """``(geometry_valid, record)``: the intersection of the named sequences' foregrounds and finite voxels with the
    export's PRE foreground and POST support."""
    valid = np.asarray(pre_foreground, bool) & np.asarray(post_support, bool)
    nonfinite = {}
    for key in keys:
        image, foreground = volumes[key]
        image = np.asarray(image)
        if image.shape != valid.shape or np.asarray(foreground).shape != valid.shape:
            raise ValueError(f"{key}: not on the export frame")
        finite = np.isfinite(image)
        nonfinite[key] = int((~finite).sum())
        valid &= np.asarray(foreground, bool) & finite
    return valid, {"voxels": int(valid.sum()), "nonfinite_voxels": nonfinite, "ignore_label": "none in ontology"}


def subtraction_pair(volumes, pre_label, pre_foreground, post_support, spacing, mode):
    """One donor pair's maps and screening for ``mode`` ``"ce"`` (R_ce) or ``"sub"`` (R_sub); see the module doc.

    Returns ``{"mode", "status", "reasons", "maps", "masks", "record"}``. ``status`` is ``BLOCKED`` (a sequence the
    mode needs is missing: only this branch stops), ``EXCLUDED`` (N or MAD rule), ``FAIL_SCREEN`` or
    ``PASS_QUANTITATIVE``; overlays stay ``pending`` in every case.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown subtraction mode {mode!r}")
    need = MODES[mode]
    overlay = {name: "pending" for name in OVERLAY_CHECKS}
    missing = [key for key in need if volumes.get(key) is None]
    base = {"mode": mode, "maps": None, "masks": None}
    if missing:
        return {**base, "status": "BLOCKED", "reasons": [f"MISSING_SEQUENCE:{key}" for key in missing],
                "record": {"overlay": overlay, "screen_rule": SCREEN_RULE}}
    pre_label = np.asarray(pre_label)
    geometry_valid, support_record = common_support(volumes, need, pre_foreground, post_support)
    region, n_record = reference_region(geometry_valid, tumour_mask(pre_label), spacing)
    z, stats, reasons = {}, {}, []
    for key in need:
        z[key], stats[key], reason = robust_z(volumes[key][0], region)
        if reason:
            reasons.append(f"{reason}:{key}")
    pre_fg = np.asarray(volumes["pre_t1ce"][1], bool)
    post_fg = np.asarray(volumes["post_t1ce"][1], bool)
    union = int((pre_fg | post_fg).sum())
    record = {"support": support_record, "N": n_record, "normalisation": stats, "overlay": overlay,
              "screen_rule": SCREEN_RULE,
              "support_overlap": {"t1ce_foreground_jaccard": float((pre_fg & post_fg).sum() / union) if union else None,
                                  "pre_foreground_covered": float(geometry_valid.sum()
                                                                  / max(int(np.asarray(pre_foreground, bool).sum()), 1))}}
    if reasons:
        empty = np.zeros(geometry_valid.shape, bool)
        return {**base, "status": "EXCLUDED", "reasons": reasons, "record": record,
                "masks": {"geometry_valid": geometry_valid, "signal_valid": empty, "N": region}}
    signal_valid = geometry_valid.copy()

    def masked(values):
        return np.where(signal_valid, values, np.nan).astype(np.float32)

    maps = {"D_time": masked(z["post_t1ce"].astype(np.float64) - z["pre_t1ce"])}
    checks = {}
    t1ce_ncc, why = ncc(volumes["pre_t1ce"][0], volumes["post_t1ce"][0], region)
    record["ncc_t1ce"] = t1ce_ncc
    record["median_abs_d_time"] = _median_abs(maps["D_time"], region)
    record["d_time_histogram_N"] = _histogram(np.asarray(maps["D_time"], np.float64)[region])
    record["saturation"] = {"D_time": saturation_fraction(maps["D_time"], signal_valid)}
    checks["ncc_t1ce"] = _check(t1ce_ncc, at_least=SCREEN_RULE["t1ce_ncc_min"])
    if why:
        reasons.append(f"{why}:t1ce")
    checks["median_abs_d_time"] = _check(record["median_abs_d_time"], at_most=SCREEN_RULE["median_abs_d_time_max"])
    if mode == "sub":
        maps["S_pre"] = masked(z["pre_t1ce"].astype(np.float64) - z["pre_t1"])
        maps["S_post"] = masked(z["post_t1ce"].astype(np.float64) - z["post_t1"])
        maps["D_enh"] = masked(maps["S_post"].astype(np.float64) - maps["S_pre"])
        record["ncc_t1_t1ce"], record["median_abs_s"] = {}, {}
        for visit in ("pre", "post"):
            value, why = ncc(volumes[f"{visit}_t1"][0], volumes[f"{visit}_t1ce"][0], region)
            record["ncc_t1_t1ce"][visit] = value
            if why:
                reasons.append(f"{why}:{visit}_t1_t1ce")
            record["median_abs_s"][visit] = _median_abs(maps[f"S_{visit}"], region)
            checks[f"ncc_t1_t1ce_{visit}"] = _check(value, at_least=SCREEN_RULE["t1_t1ce_ncc_min"])
            checks[f"median_abs_s_{visit}"] = _check(record["median_abs_s"][visit],
                                                     at_most=SCREEN_RULE["median_abs_s_max"])
        record["median_abs_d_enh_exploratory"] = _median_abs(maps["D_enh"], region)
        record["saturation"]["D_enh"] = saturation_fraction(maps["D_enh"], signal_valid)
    record["checks"] = checks
    failed = [name for name, value in checks.items() if value != "pass"]
    status = "PASS_QUANTITATIVE" if not failed else "FAIL_SCREEN"
    reasons.extend(f"SCREEN_{checks[name].upper()}:{name}" for name in failed)
    return {**base, "status": status, "reasons": reasons, "maps": maps, "record": record,
            "masks": {"geometry_valid": geometry_valid, "signal_valid": signal_valid, "N": region}}


def polarity_self_check():
    """A phantom run of ``subtraction_pair``: a bright blob added to POST T1ce gives a positive ``D_time`` there, and
    T1ce enhancement over T1 gives a positive ``S`` there. Returns ``(ok, record)``; used as a recorded run check."""
    rng = np.random.default_rng(2026)
    shape = (30, 60, 60)
    zz, yy, xx = np.indices(shape)
    support = np.zeros(shape, bool)
    support[2:-2, 2:-2, 2:-2] = True
    label = np.zeros(shape, np.uint8)
    label[4:7, 4:7, 4:7] = 1
    base = rng.normal(0.0, 1.0, shape).astype(np.float32)
    blob = ((zz - 15) ** 2 + (yy - 40) ** 2 + (xx - 40) ** 2) <= 9
    pre_t1 = base.copy()
    pre_t1ce = base.copy()
    post_t1 = base.copy()
    post_t1ce = base.copy()
    post_t1ce[blob] += 5.0
    volumes = {name: (image, support.copy()) for name, image in
               (("pre_t1", pre_t1), ("pre_t1ce", pre_t1ce), ("post_t1", post_t1), ("post_t1ce", post_t1ce))}
    out = subtraction_pair(volumes, label, support, support, (1.0, 1.0, 1.0), "sub")
    if out["maps"] is None:
        return False, {"status": out["status"], "reasons": out["reasons"]}
    d_blob = float(np.nanmedian(out["maps"]["D_time"][blob]))
    s_blob = float(np.nanmedian(out["maps"]["S_post"][blob]))
    ok = d_blob > 0 and s_blob > 0
    return ok, {"median_D_time_blob": d_blob, "median_S_post_blob": s_blob}
