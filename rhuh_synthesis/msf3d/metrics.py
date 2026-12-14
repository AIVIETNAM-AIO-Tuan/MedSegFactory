"""EXP-2026-029 readings (card ``experiments/registry/EXP-2026-029.md`` §8.1-§8.4), numpy on the CPU.

Every array is on the SOURCE frame (export RAS 1 mm) after the inverse geometric transform: ``[Z, Y, X]`` volumes,
labels with IDs 0-3 (1 = weak cavity W, rule-derived; 2 = expert ID 2; 3 = expert rET). Thresholds come from the frozen
config (``codec_gate`` and ``capacity``); they are the card's proposed engineering choices, not clinical thresholds.
Two TRAIN patients: capacity only, no population statistics, never PROMOTE. Nothing here names a patient.

Reused unchanged (so the readings equal EXP020/021's on a shared fixture): ``k1_joint_refine_metrics`` (``dice``,
``match_components``, ``label_reading``, ``negative_reading``, ``cavity_reading``, ``pair_values``, ``swapped_check``,
``z_gradient``) and ``k1_joint_refine_geometry`` (``shell_of``, ``cavity_rim``, the 26-connected structure),
``skeleton_test.f_scale``.

Literal readings chosen where the card is ambiguous (each one is also listed in the implementer's report):

1. Codec piece recall (§8.1.3) = locked reference pieces matched one to one by ``match_components`` (overlap >= 1
   voxel) / all locked pieces; the A2 pass count (recall and Dice >= 0.5) is reported next to it, not gated.
2. Codec ID1/ID2 Dice: reported per case with the class; the mean-per-class 0.90 is evaluated and flagged
   (``class_dice_proposal_pass``) but is not part of CODEC_PASS (config key ``class_dice_mean_min_proposal``).
3. Codec regions: Dice, MAE, PSNR and z profile on ``valid`` (A ∩ POST support, "A hợp lệ"); the negative-case false
   ID3 count on the whole volume (every voxel of the source frame). A landmark piece whose reference shell is under
   ``min_shell_voxels`` or whose original contrast D is 0 is NA, and NA never passes ("không coi ... là pass").
4. Capacity fit vs safety (§8.3, by bullet heading): fit = the "khớp cục bộ" bullet (P1 ROI Dice ID3, both landmark
   pieces, both D, N1 ROI false ID3, cavity L and kappa on all six images) plus the "toàn thể tích" bullet (P1 whole
   valid Dice ID3, N1 whole-volume ID3 after its whole-volume negativity is confirmed); safety = the "bảo toàn"
   bullet (MAE(RAW, PRE) on A outside F per case/seed, EDIT = PRE outside F voxel-exact).
5. Matching in the ROI is EXP021 A2's: every 26-connected reference ID3 component of the ROI competes for the
   generated components; the two landmark pieces (3 and 41 voxels, complete in the ROI) are read from that matching.
6. D uses the reference ID0 shell {1 < d <= 3 mm} around the reference piece inside the ROI ∩ valid (never a shell
   chosen from a generated mask); ratio = |D_out| / |D_post|; same sign required.
7. Q14 decides on the ROI matrix; the whole-volume matrix is reported separately. NA when any generated ID3 mask or
   its rim is empty, when two generated ID3 masks are identical, or a value is missing. A tie (g_i = 0) does not
   discriminate.
8. U/V boundary: a U voxel (ID3 only in a) is "boundary" when it lies within 1 mm of b's ID3 (the voxels where a's
   rET only moved b's edge), otherwise "deep"; V symmetric with a's ID3. Without the other mask every voxel is deep.
9. Decision precedence (``capacity_reading``): BLOCKED (technical) -> REJECT (a definite FULL16 safety failure) ->
   INCONCLUSIVE (a missing FULL16 reference) -> CAPACITY_FAIL (a definite FULL16 fit failure) -> INCONCLUSIVE (a
   missing SELF16 control) -> FIT_DIFFERENCE_ONLY (SELF16 does not pass) -> Q14 readings. Never PROMOTE.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .. import k1_joint_refine_geometry as KG
from .. import k1_joint_refine_metrics as KM
from ..skeleton_test import f_scale

CAVITY_ID, OEDEMA_ID, RET_ID = KG.CAVITY_ID, KG.OEDEMA_ID, KG.RET_ID
FULL = KG.FULL
LANDMARK_SIZES = (3, 41)  # the two complete P1 pieces of EXP021/025 (card §8.1.3, §8.3), identified by voxel count
CODEC_PASS, BLOCKED_CODEC = "CODEC_PASS", "BLOCKED_CODEC"
CLASS_SEPARATED, SCALAR = "class_separated_rgb", "scalar_id_over_max_rgb"
RGB2GRAY = np.array([0.2125, 0.7154, 0.0721], np.float64)
LATENT_EDGES = np.linspace(-4.0, 4.0, 33)
DECISIONS = ("BLOCKED", "REJECT", "INCONCLUSIVE", "CAPACITY_FAIL", "FIT_DIFFERENCE_ONLY",
             "BOTH_PASS_NO_SPECIFIC_ADVANTAGE", "FULL16_PAIRING_SIGNAL")
SCOPE = ("two locked TRAIN patients (P1, N1) under oracle_capacity (observed K_obs, h_obs): capacity only; no "
         "PROMOTE, no generalization, no population CI; synthetic images and labels, not ground truth")


# ------------------------------------------------------------------------------------------------ helpers ----

def _vol(value, name, dtype=None):
    array = np.asarray(value) if dtype is None else np.asarray(value, dtype)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3 or not array.size:
        raise ValueError(f"{name} must be a nonempty [Z, Y, X] volume")
    return array


def _ids(value, name):
    array = _vol(value, name)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must hold integer IDs")
    if array.size and (int(array.min()) < 0 or int(array.max()) > 3):
        raise ValueError(f"{name} must hold IDs 0-3")
    return array


def _same_shape(*arrays):
    shapes = {tuple(np.shape(a)) for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"arrays disagree in shape: {sorted(shapes)}")


def unknown_of(ref, like):
    """M = A ∩ ¬POST support of a reference (``ref["unknown"]``, cohort's missing-support set): never scored. A
    reference without the key has no unknown voxels (every generated ID 3 then counts, the conservative reading)."""
    value = ref.get("unknown")
    return np.zeros(np.shape(like), bool) if value is None else np.asarray(value, bool)


def id3_counts(ids, label, unknown):
    """Generated ID 3 that is not reference ID 3: ``raw`` on the whole grid, ``in_unknown`` on M, ``scored`` = raw
    minus M (outside the brain and the referenced background still count)."""
    gen = np.asarray(ids) == RET_ID
    off = gen & (np.asarray(label) != RET_ID)
    unknown = np.asarray(unknown, bool)
    return {"raw": int(off.sum()), "in_unknown": int((off & unknown).sum()), "scored": int((off & ~unknown).sum())}


def _mean(values, region):
    region = np.asarray(region, bool)
    return float(np.asarray(values, np.float64)[region].mean()) if region.any() else None


def _float(value):
    return None if value is None else float(value)


def voxel_ml(spacing):
    return float(np.prod(np.asarray(spacing, float))) / 1000.0


def roi_slices(roi):
    """Source-frame slices of a ROI ``{"start": [z, y, x], "shape": [d, h, w]}``."""
    return KG.patch_slices(roi["start"], roi["shape"])


def cut(array, roi):
    return KG.cut(array, roi["start"], roi["shape"])


def mae(a, b, region):
    return _mean(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)), region)


def psnr(a, b, region, data_range=1.0):
    """PSNR on ``region`` with the given data range; None for an empty region or identical values (infinite)."""
    region = np.asarray(region, bool)
    if not region.any():
        return None
    mse = float(((np.asarray(a, np.float64) - np.asarray(b, np.float64))[region] ** 2).mean())
    return None if mse == 0.0 else 10.0 * math.log10(float(data_range) ** 2 / mse)


def z_profile(a, b, region):
    """Per-axial-slice (axis 0) means of ``a`` and ``b`` over ``region``: mean and max |difference| (slices without a
    region voxel are skipped)."""
    region = np.asarray(region, bool)
    counts = region.sum(axis=(1, 2))
    keep = counts > 0
    if not keep.any():
        return {"slices": 0, "mean_abs_deviation": None, "max_abs_deviation": None}
    pa = (np.where(region, np.asarray(a, np.float64), 0.0).sum(axis=(1, 2))[keep]) / counts[keep]
    pb = (np.where(region, np.asarray(b, np.float64), 0.0).sum(axis=(1, 2))[keep]) / counts[keep]
    dev = np.abs(pa - pb)
    return {"slices": int(keep.sum()), "mean_abs_deviation": float(dev.mean()), "max_abs_deviation": float(dev.max())}


def label_boundary(label, region):
    """Voxels of ``region`` whose label differs from at least one of their 6 face neighbours inside the array."""
    label = np.asarray(label)
    edge = np.zeros(label.shape, bool)
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        diff = label[tuple(a)] != label[tuple(b)]
        edge[tuple(a)] |= diff
        edge[tuple(b)] |= diff
    return edge & np.asarray(region, bool)


def _gradient_magnitude(image):
    return np.sqrt(sum(g ** 2 for g in np.gradient(np.asarray(image, np.float64))))


def edge_blur(original, decoded, label, region):
    """Mean gradient magnitude on the label boundary (``label_boundary``) of the original and of the decoded image,
    and decoded / original (< 1: blurrier). None when there is no boundary or the original has no gradient there."""
    edge = label_boundary(label, region)
    if not edge.any():
        return {"boundary_voxels": 0, "original": None, "decoded": None, "ratio": None}
    o = float(_gradient_magnitude(original)[edge].mean())
    d = float(_gradient_magnitude(decoded)[edge].mean())
    return {"boundary_voxels": int(edge.sum()), "original": o, "decoded": d, "ratio": None if o == 0.0 else d / o}


def latent_summary(mean, logvar):
    """Posterior moments of one encoded volume: KL(q || N(0, I)) per element (mean), the histogram of the posterior
    mean on fixed edges -4..4 (32 bins) with under/overflow, and simple statistics."""
    m = np.asarray(mean, np.float64)
    lv = np.asarray(logvar, np.float64)
    if m.shape != lv.shape or not m.size:
        raise ValueError("mean and logvar must share a nonempty shape")
    kl = 0.5 * (m ** 2 + np.exp(lv) - 1.0 - lv)
    counts, _ = np.histogram(m, bins=LATENT_EDGES)
    return {"elements": int(m.size), "kl_mean": float(kl.mean()), "mean_mean": float(m.mean()),
            "mean_std": float(m.std()), "logvar_mean": float(lv.mean()),
            "histogram_edges": [float(e) for e in LATENT_EDGES], "histogram": [int(c) for c in counts],
            "underflow": int((m < LATENT_EDGES[0]).sum()), "overflow": int((m > LATENT_EDGES[-1]).sum())}


# ------------------------------------------------------------------------------------------------- pieces ----

def components(mask):
    """26-connected components ``(labelled, count)``."""
    return ndimage.label(np.asarray(mask, bool), structure=FULL)


def piece_masks(label):
    """The 26-connected ID 3 components of a label volume, in ndimage order: ``(masks, sizes)``."""
    labelled, count = components(np.asarray(label) == RET_ID)
    masks = [labelled == k for k in range(1, count + 1)]
    return masks, [int(m.sum()) for m in masks]


def merges_splits(reference_masks, predicted):
    """Generated components touching >= 2 reference pieces (merges) and reference pieces touching >= 2 generated
    components (splits)."""
    labelled, count = components(predicted)
    owners = [set(np.unique(labelled[np.asarray(m, bool)]).tolist()) - {0} for m in reference_masks]
    splits = sum(len(o) >= 2 for o in owners)
    merges = sum(sum(j in o for o in owners) >= 2 for j in range(1, count + 1))
    return {"generated_components": int(count), "merges": int(merges), "splits": int(splits)}


def landmark_pieces(label, roi, *, sizes=LANDMARK_SIZES):
    """``(record, masks)``: the whole-volume 26-connected ID 3 pieces of ``sizes`` voxels that lie entirely inside the
    ROI, exactly one per size (card §8.3 "hai mảnh nguyên vẹn"); otherwise NOT_IDENTIFIED with the reason."""
    if roi is None:
        return {"status": "NOT_IDENTIFIED", "reason": "no ROI"}, {}
    masks, piece_sizes = piece_masks(label)
    inside = np.zeros(np.shape(label), bool)
    inside[roi_slices(roi)] = True
    found, record = {}, {"status": "IDENTIFIED", "sizes": [int(s) for s in sizes]}
    for size in sizes:
        hits = [k for k, (m, n) in enumerate(zip(masks, piece_sizes)) if n == size and not (m & ~inside).any()]
        if len(hits) != 1:
            return {"status": "NOT_IDENTIFIED",
                    "reason": f"{len(hits)} complete piece(s) of {size} voxels inside the ROI (need exactly 1)"}, {}
        found[int(size)] = masks[hits[0]]
    return record, found


def piece_contrast(image, mask, shell):
    """D = mean image on the piece minus mean on its shell; None when either is empty."""
    mask, shell = np.asarray(mask, bool), np.asarray(shell, bool)
    if not mask.any() or not shell.any():
        return None
    image = np.asarray(image, np.float64)
    return float(image[mask].mean() - image[shell].mean())


def contrast_check(output, reference, low, high):
    """``k1_joint_refine_metrics.component_image``'s rule on one piece: same sign as the reference and |D_out| /
    |D_ref| in [low, high]. NA (pass None) when a contrast is missing or the reference is 0."""
    if output is None or reference is None or reference == 0.0:
        return {"output_contrast": output, "reference_contrast": reference, "same_sign": None,
                "magnitude_ratio": None, "status": "NA", "pass": None}
    ratio = abs(output) / abs(reference)
    same = bool(output * reference > 0)
    ok = bool(same and float(low) <= ratio <= float(high))
    return {"output_contrast": float(output), "reference_contrast": float(reference), "same_sign": same,
            "magnitude_ratio": float(ratio), "status": "PASS" if ok else "FAIL", "pass": ok}


def cavity_check(reading, min_voxels, max_l, min_kappa):
    """Card §8.3: L <= max_L and kappa >= min_kappa, each region >= ``min_voxels``; under the floor the reference is
    missing (pass None, ``MISSING_REFERENCE``)."""
    if reading is None:
        return {"status": "MISSING_REFERENCE", "reason": "no weak cavity W", "pass": None}
    if reading["cavity_voxels"] < int(min_voxels) or reading["rim_voxels"] < int(min_voxels):
        return {**reading, "status": "MISSING_REFERENCE", "reason": "cavity ROI or rim under the floor", "pass": None}
    ok = bool(reading["L"] <= float(max_l) and reading["kappa"] >= float(min_kappa))
    return {**reading, "status": "PASS" if ok else "FAIL", "pass": ok}


def cavity_reading_on(image, w, valid, label, level, spacing, roi=None):
    """KM.cavity_reading with EXP020's regions (``KG.cavity_rim``) on a ROI or on the whole volume; None without W."""
    if w is None:
        return None
    w = np.asarray(w, bool)
    shape = np.shape(w)
    if roi is None:
        roi = {"start": [0, 0, 0], "shape": list(shape)}
    cavity, rim = KG.cavity_rim(w, cut(valid, roi), cut(label, roi), roi["start"], roi["shape"], spacing)
    return KM.cavity_reading(cut(image, roi), cavity, rim, level)


# -------------------------------------------------------------------------------------------------- codec ----

def codec_case_reading(*, alias, ref, ids, image, rule, clip_fraction=None, moments=None, landmarks=None):
    """Every §8.1.2 reading of one case and one round trip (label ``ids`` decoded with one codec, ``image`` the
    decoded T1ce of the same posterior mode) against the locked target ``ref`` (keys ``label``, ``post``, ``valid``,
    ``F``, ``level``, ``spacing``, optional ``W``). ``landmarks``: ``(record, {size: mask})`` for the case that holds
    the two P1 pieces."""
    label = _ids(ref["label"], "reference label")
    ids = _ids(ids, "decoded ids")
    post, image = _vol(ref["post"], "POST", np.float64), _vol(image, "decoded image", np.float64)
    valid, edit = np.asarray(ref["valid"], bool), np.asarray(ref["F"], bool)
    _same_shape(label, ids, post, image, valid, edit)
    spacing, level = ref["spacing"], ref["level"]
    if not np.isfinite(image).all():
        return {"alias": alias, "finite": False}
    positive = bool((label == RET_ID).any())
    row = {"alias": alias, "finite": True, "positive": positive}
    row["id3_dice"] = KM.dice((ids == RET_ID) & valid, (label == RET_ID) & valid) if positive else None
    for k, name in ((CAVITY_ID, "id1_dice"), (OEDEMA_ID, "id2_dice")):
        present = bool(((label == k) & valid).any())
        row[name] = KM.dice((ids == k) & valid, (label == k) & valid) if present else None
    unknown = unknown_of(ref, label)
    scored = (ids == RET_ID) & ~unknown  # M never joins or splits a generated piece
    row["false_id3"] = id3_counts(ids, label, unknown)
    row["false_id3_whole_volume"] = row["false_id3"]["scored"]
    row["volumes_ml"] = {str(k): {"original": float((label == k).sum()) * voxel_ml(spacing),
                                  "decoded": float((ids == k).sum()) * voxel_ml(spacing),
                                  "decoded_in_unknown": float(((ids == k) & unknown).sum()) * voxel_ml(spacing)}
                         for k in (1, 2, 3)}
    masks, sizes = piece_masks(label)
    matched, _, _ = KM.match_components(masks, scored)
    row["pieces"] = [{"piece": k + 1, "voxels": n, "matched": m["generated_component"] is not None,
                      "recall": m["recall"], "component_dice": m["component_dice"],
                      "generated_voxels": m["generated_voxels"]} for k, (n, m) in enumerate(zip(sizes, matched))]
    row["piece_counts"] = {"original": len(masks), **merges_splits(masks, scored)}
    row["image"] = {"mae_valid": mae(image, post, valid), "mae_outside_F": mae(image, post, valid & ~edit),
                    "psnr_valid": psnr(image, post, valid), "z_profile": z_profile(image, post, valid),
                    "edge_blur": edge_blur(post, image, label, valid), "clip_fraction": _float(clip_fraction)}
    w = ref.get("W")
    row["cavity"] = {"original": cavity_reading_on(post, w, valid, label, level, spacing),
                     "decoded": cavity_reading_on(image, w, valid, label, level, spacing)}
    row["latents"] = None if moments is None else latent_summary(*moments)
    if landmarks is not None:
        row["landmarks"] = landmark_reading(landmarks, label, ids, image, post, valid, spacing, rule,
                                            unknown=unknown)
    return row


def landmark_reading(landmarks, label, ids, image, post, valid, spacing, rule, *, unknown=None):
    """The two P1 pieces in a codec round trip: one-to-one matching among all whole-volume pieces (generated ID 3 on
    the unknown set M excluded), recall and Dice, and D (reference ID0 shell 1-3 mm inside valid) of the decoded image
    against the original's."""
    record, found = landmarks
    if record.get("status") != "IDENTIFIED":
        return {"status": "NOT_IDENTIFIED", "reason": record.get("reason"), "pieces": {}}
    masks, _ = piece_masks(label)
    unknown = np.zeros(np.shape(label), bool) if unknown is None else np.asarray(unknown, bool)
    rows, _, _ = KM.match_components(masks, (np.asarray(ids) == RET_ID) & ~unknown)
    background = valid & (np.asarray(label) == 0)
    low, high = rule["contrast_ratio"]
    out = {}
    for size, mask in sorted(found.items()):
        index = next(k for k, m in enumerate(masks) if np.array_equal(m, mask))
        shell = KG.shell_of(mask, background, spacing, inner_mm=rule["shell_mm"][0], outer_mm=rule["shell_mm"][1])
        enough = int(shell.sum()) >= int(rule["min_shell_voxels"])
        check = contrast_check(piece_contrast(image, mask, shell) if enough else None,
                               piece_contrast(post, mask, shell) if enough else None, low, high)
        m = rows[index]
        label_ok = bool(m["recall"] >= float(rule["landmark_piece_min"])
                        and m["component_dice"] >= float(rule["landmark_piece_min"]))
        out[str(size)] = {"voxels": int(mask.sum()), "recall": m["recall"], "component_dice": m["component_dice"],
                          "shell_voxels": int(shell.sum()), "contrast": check, "label_pass": label_ok,
                          "pass": None if check["pass"] is None else bool(label_ok and check["pass"])}
    return {"status": "IDENTIFIED", "pieces": out}


def codec_gate(case_rows, rule, *, expected_pieces=None):
    """The §8.1.3 gates of one round trip (one codec, one posterior mode) over every case: each gate True / False /
    None (None = not evaluable, never a pass)."""
    if not case_rows or not all(r.get("finite") for r in case_rows):
        bad = sorted(r["alias"] for r in case_rows if not r.get("finite"))
        return {"pass": False, "gates": {}, "reasons": [f"non-finite decoded image: {bad}" if bad else "no cases"]}
    positives = [r for r in case_rows if r["positive"]]
    negatives = [r for r in case_rows if not r["positive"]]
    pieces = [p for r in positives for p in r["pieces"]]
    matched = sum(p["matched"] for p in pieces)
    a2 = sum(p["recall"] >= 0.5 and p["component_dice"] >= 0.5 for p in pieces)
    id3 = [r["id3_dice"] for r in positives]
    id3_mean = float(np.mean([0.0 if v is None else v for v in id3])) if id3 else None
    gates, values = {}, {}
    values["id3_dice_mean"] = id3_mean
    gates["id3_dice_mean"] = None if id3_mean is None else bool(id3_mean >= float(rule["id3_dice_mean_min"]))
    values["piece_recall"] = matched / len(pieces) if pieces else None
    values["pieces"] = {"total": len(pieces), "matched": int(matched), "a2_pass": int(a2),
                        "expected": expected_pieces}
    gates["piece_recall"] = None if not pieces else bool(values["piece_recall"] >= float(rule["piece_recall_min"]))
    worst = max((r["false_id3_whole_volume"] for r in negatives), default=None)
    values["negative_false_id3_max"] = worst
    gates["negative_false_id3"] = None if worst is None else bool(worst <= int(rule["negative_false_id3_max"]))
    maes = [r["image"]["mae_valid"] for r in case_rows]
    values["image_mae_max"] = None if any(v is None for v in maes) else float(max(maes))
    gates["image_mae"] = None if values["image_mae_max"] is None else bool(
        values["image_mae_max"] <= float(rule["image_mae_max"]))
    marks = [r["landmarks"] for r in case_rows if "landmarks" in r]
    if len(marks) != 1 or marks[0]["status"] != "IDENTIFIED":
        gates["landmark_pieces"] = None
        values["landmark_pieces"] = marks[0] if len(marks) == 1 else {"status": "NOT_IDENTIFIED",
                                                                      "reason": f"{len(marks)} landmark cases"}
    else:
        results = [p["pass"] for p in marks[0]["pieces"].values()]
        values["landmark_pieces"] = marks[0]
        gates["landmark_pieces"] = None if any(v is None for v in results) or len(results) != len(
            LANDMARK_SIZES) else all(results)
    class_means = {}
    for name in ("id1_dice", "id2_dice"):
        present = [r[name] for r in case_rows if r[name] is not None]
        class_means[name] = float(np.mean(present)) if present else None
    proposal = [v for v in class_means.values() if v is not None]
    values["class_dice_means"] = class_means
    values["class_dice_proposal_pass"] = (None if not proposal else
                                          all(v >= float(rule["class_dice_mean_min_proposal"]) for v in proposal))
    values["clip_fraction_max"] = max((r["image"]["clip_fraction"] for r in case_rows
                                       if r["image"]["clip_fraction"] is not None), default=None)
    reasons = [f"{name}: {'not evaluable' if ok is None else 'failed'}" for name, ok in gates.items() if ok is not True]
    flags = ["CLASS_DICE_PROPOSAL_FAIL"] if values["class_dice_proposal_pass"] is False else []
    if expected_pieces is not None and pieces and len(pieces) != int(expected_pieces):
        flags.append("PIECE_COUNT_DIFFERS_FROM_LOCK")
    return {"pass": not reasons, "gates": gates, "values": values, "reasons": reasons, "flags": flags,
            "cases": len(case_rows), "positive_cases": len(positives), "negative_cases": len(negatives)}


def format_gate(rows, max_error):
    """Card §8.1.2 without the VAE: IDs voxel-identical and image max error <= ``max_error`` for every case."""
    bad = sorted(r["alias"] for r in rows if not (r.get("ids_equal") is True
                                                    and r.get("image_max_error") is not None
                                                    and float(r["image_max_error"]) <= float(max_error)))
    return {"pass": bool(rows) and not bad, "failed_cases": bad, "cases": len(rows), "max_error": float(max_error)}


def codec_decision(codec, path, format_result, gates):
    """CODEC_PASS only when the format round trip is exact and EVERY posterior round trip (mean and each seed) passes
    every gate (card: report every round trip, never the best one); else BLOCKED_CODEC for that path."""
    reasons = [] if format_result["pass"] else [f"format round trip: {format_result['failed_cases'] or 'no cases'}"]
    for mode, gate in gates.items():
        reasons += [f"{mode}: {r}" for r in gate["reasons"]]
    if not gates:
        reasons.append("no posterior round trip")
    flags = sorted({f for gate in gates.values() for f in gate.get("flags", [])})
    return {"codec": codec, "path": path, "decision": CODEC_PASS if not reasons else BLOCKED_CODEC,
            "reasons": reasons, "flags": flags, "round_trips": sorted(gates)}


# ----------------------------------------------------------------------------------------------- capacity ----

def km_rule(cfg_capacity):
    """The EXP020 rule keys ``k1_joint_refine_metrics`` reads, from the 029 ``capacity`` block."""
    c = cfg_capacity
    return {"id3_dice_min": c["id3_dice_min"], "component_recall_min": c["piece_recall_min"],
            "component_dice_min": c["piece_dice_min"], "negative_id3_voxels_max": c["negative_false_id3_max"],
            "dark_f": c["dark_f"]}


def preservation(raw, pre, ids, a_mask, edit, alpha, rule, *, valid=None, unknown=None):
    """Card §8.3 "Bảo toàn": MAE(RAW, PRE) on A outside F (<= ``preservation_mae_max``; the gate region is unchanged),
    p95, max, the share of voxels changed by more than ``changed_threshold``, generated ID 3 outside F; EDIT = alpha
    RAW + (1 - alpha) PRE must equal PRE outside F voxel for voxel. Descriptive split of the MAE: valid outside F and
    the unknown set M (where a filled TRAIN target holds PRE)."""
    raw, pre = np.asarray(raw, np.float32), np.asarray(pre, np.float32)
    region = np.asarray(a_mask, bool) & ~np.asarray(edit, bool)
    alpha = np.asarray(alpha, np.float32)
    diff = np.abs(raw.astype(np.float64) - pre.astype(np.float64))
    out = {"voxels": int(region.sum())}
    if region.any():
        values = diff[region]
        out.update(mae=float(values.mean()), p95=float(np.percentile(values, 95)), max=float(values.max()),
                   share_changed=float((values > float(rule["changed_threshold"])).mean()))
    else:
        out.update(mae=None, p95=None, max=None, share_changed=None)
    out["id3_outside_F"] = int(((np.asarray(ids) == RET_ID) & ~np.asarray(edit, bool)).sum())
    parts = {"A_outside_F": out["mae"]}
    if valid is not None:
        parts["valid_outside_F"] = mae(raw, pre, np.asarray(valid, bool) & ~np.asarray(edit, bool))
    if unknown is not None:
        unknown = np.asarray(unknown, bool)
        parts["unknown"] = mae(raw, pre, unknown)
        out["unknown_voxels"] = int(unknown.sum())
        out["id3_in_unknown"] = int(((np.asarray(ids) == RET_ID) & unknown).sum())
    out["mae_parts"] = parts
    edit_image = alpha * raw + (np.float32(1.0) - alpha) * pre
    outside = ~np.asarray(edit, bool)
    out["edit_equals_pre_outside_F"] = bool(np.array_equal(edit_image[outside], pre[outside]))
    out["mae_pass"] = None if out["mae"] is None else bool(out["mae"] <= float(rule["preservation_mae_max"]))
    out["pass"] = (None if out["mae_pass"] is None else bool(out["mae_pass"] and out["edit_equals_pre_outside_F"]))
    if not out["edit_equals_pre_outside_F"]:
        out["pass"] = False
    return out


def _roi_reference_components(label_roi, label, roi):
    """Every 26-connected reference ID 3 component of the ROI with its completeness (whole-volume component inside)."""
    labelled, _ = components(np.asarray(label) == RET_ID)
    frame_cut = cut(labelled, roi)
    patch, n = components(np.asarray(label_roi) == RET_ID)
    rows, masks = [], []
    for k in range(1, n + 1):
        mask = patch == k
        owners = np.unique(frame_cut[mask])
        complete = len(owners) == 1 and owners[0] > 0 and int((labelled == owners[0]).sum()) == int(mask.sum())
        rows.append({"component": k, "voxels": int(mask.sum()), "complete": bool(complete)})
        masks.append(mask)
    return rows, masks


def positive_roi(image, ids, ref, rule):
    """P1 in the historical ROI (card §8.3, EXP021 A2): ``label_reading`` with the two complete landmark pieces as the
    eligible ones, and D of both pieces against the real POST (reference ID0 shell inside ROI ∩ valid)."""
    roi = ref["roi"]
    label, valid, spacing = np.asarray(ref["label"]), np.asarray(ref["valid"], bool), ref["spacing"]
    label_roi, valid_roi = cut(label, roi), cut(valid, roi)
    rows, masks = _roi_reference_components(label_roi, label, roi)
    landmark = {}
    for size in LANDMARK_SIZES:
        hits = [k for k, r in enumerate(rows) if r["complete"] and r["voxels"] == size]
        landmark[size] = hits[0] if len(hits) == 1 else None
    identified = all(v is not None for v in landmark.values())
    meta = [{"component": r["component"], "eligible": identified and k in landmark.values()}
            for k, r in enumerate(rows)]
    km = km_rule(rule)
    labels = KM.label_reading(cut(ids, roi), label_roi, valid_roi, meta, masks, spacing, km)
    low, high = rule["contrast_ratio"]
    background = valid_roi & (label_roi == 0)
    pieces = {}
    for size, k in landmark.items():
        if k is None:
            pieces[str(size)] = {"status": "NOT_IDENTIFIED", "pass": None}
            continue
        shell = KG.shell_of(masks[k], background, spacing, inner_mm=rule["shell_mm"][0], outer_mm=rule["shell_mm"][1])
        enough = int(shell.sum()) >= int(rule["min_shell_voxels"])
        check = contrast_check(piece_contrast(cut(image, roi), masks[k], shell) if enough else None,
                               piece_contrast(cut(ref["post"], roi), masks[k], shell) if enough else None, low, high)
        match = labels["components"][k]
        label_ok = bool(match["pass"])
        pieces[str(size)] = {"status": "IDENTIFIED", "component": rows[k]["component"], "voxels": rows[k]["voxels"],
                             "recall": match["recall"], "component_dice": match["component_dice"],
                             "shell_voxels": int(shell.sum()), "label_pass": label_ok, "contrast": check,
                             "pass": None if check["pass"] is None else bool(label_ok and check["pass"])}
    dice_ok = None if labels["id3_dice"] is None else bool(labels["id3_dice"] >= float(rule["id3_dice_min"]))
    piece_values = [p["pass"] for p in pieces.values()]
    fit = (None if not identified or dice_ok is None or any(v is None for v in piece_values)
           else bool(dice_ok and all(piece_values)))
    return {"roi": {"start": [int(v) for v in roi["start"]], "shape": [int(v) for v in roi["shape"]]},
            "labels": labels, "id3_dice_pass": dice_ok, "landmarks_identified": identified, "pieces": pieces,
            "fit": fit}


def volume_labels(ids, ref):
    """Whole-volume readings (card §8.3 "Toàn thể tích"): Dice per class on valid, every 26-connected piece with the
    one-to-one matching, false positives, mL, precision, recall and volume error."""
    label, valid, spacing = np.asarray(ref["label"]), np.asarray(ref["valid"], bool), ref["spacing"]
    ids = np.asarray(ids)
    ml = voxel_ml(spacing)
    unknown = unknown_of(ref, label)
    scored = (ids == RET_ID) & ~unknown  # M never joins or splits a generated piece
    out = {"dice": {str(k): KM.dice((ids == k) & valid, (label == k) & valid) for k in (1, 2, 3)}}
    pred, truth = (ids == RET_ID) & valid, (label == RET_ID) & valid
    hit = int((pred & truth).sum())
    masks, sizes = piece_masks(label)
    matched, _, count = KM.match_components(masks, scored)
    out.update(id3_precision=hit / int(pred.sum()) if pred.any() else None,
               id3_recall=hit / int(truth.sum()) if truth.any() else None,
               id3_fp_voxels=int((pred & ~truth).sum()), id3_fp_ml=float((pred & ~truth).sum()) * ml,
               id3_ml={"generated": float(pred.sum()) * ml, "reference": float(truth.sum()) * ml},
               id3_volume_error_ml=float(pred.sum() - truth.sum()) * ml,
               id3_voxels_whole_volume=int(scored.sum()), id3_voxels_raw=int((ids == RET_ID).sum()),
               id3_voxels_in_unknown=int(((ids == RET_ID) & unknown).sum()), false_id3=id3_counts(ids, label, unknown),
               pieces=[{"piece": k + 1, "voxels": n, **{key: m[key] for key in ("recall", "component_dice",
                                                                                 "generated_voxels")}}
                       for k, (n, m) in enumerate(zip(sizes, matched))],
               generated_components=int(count), **{k: v for k, v in merges_splits(masks, scored).items()
                                                    if k != "generated_components"})
    return out


def capacity_row(*, arm, alias, seeds, image, ids, ref, rule, out_of_range_fraction=None):
    """Every §8.3 reading of one oracle_capacity output (case x seed pair) and its fit / safety verdicts (True, False
    or None = a missing reference)."""
    head = {"arm": arm, "alias": alias, "seeds": [int(s) for s in seeds], "kind": "capacity"}
    image = _vol(image, "image", np.float32)
    ids = _ids(ids, "ids")
    _same_shape(image, ids, ref["label"], ref["pre"], ref["valid"])
    if not np.isfinite(image).all():
        return {**head, "finite": False, "fit": None, "safety": None, "missing": ["non-finite image"]}
    spacing, level = ref["spacing"], ref["level"]
    positive = bool(ref["positive"])
    row = {**head, "finite": True, "positive": positive, "out_of_range_fraction": _float(out_of_range_fraction)}
    missing, fit_parts = [], {}
    roi = ref.get("roi")
    if roi is None:
        missing.append("no historical ROI")
        fit_parts["roi"] = None
    elif positive:
        row["roi"] = positive_roi(image, ids, ref, rule)
        fit_parts["roi"] = row["roi"]["fit"]
        if not row["roi"]["landmarks_identified"]:
            missing.append("landmark pieces not identified in the ROI")
    else:
        unknown = unknown_of(ref, ids)
        scored_ids = np.where(unknown, 0, ids).astype(ids.dtype)  # M is not scored; raw counts are kept below
        row["roi"] = {"negative": KM.negative_reading(cut(scored_ids, roi), cut(ref["valid"], roi), spacing,
                                                      km_rule(rule)),
                      "id3_voxels_raw": int((cut(ids, roi) == RET_ID).sum()),
                      "id3_voxels_in_unknown": int(((cut(ids, roi) == RET_ID) & cut(unknown, roi)).sum())}
        fit_parts["roi"] = bool(row["roi"]["negative"]["pass"])
    row["volume"] = volume_labels(ids, ref)
    if positive:
        d = row["volume"]["dice"]["3"]
        fit_parts["volume"] = None if d is None else bool(d >= float(rule["id3_dice_min"]))
    else:
        negative_confirmed = not bool((np.asarray(ref["label"]) == RET_ID).any())
        row["volume"]["negative_confirmed_whole_volume"] = negative_confirmed
        if negative_confirmed:
            fit_parts["volume"] = bool(row["volume"]["id3_voxels_whole_volume"] <= int(rule["negative_false_id3_max"]))
        else:
            fit_parts["volume"] = None
            missing.append("N1 is negative only locally: no whole-volume negative control")
    w = ref.get("W")
    reading = None if roi is None else cavity_reading_on(image, w, ref["valid"], ref["label"], level, spacing, roi)
    row["cavity_roi"] = cavity_check(reading, rule["min_region_voxels"], rule["cavity_max_L"], rule["cavity_min_kappa"])
    fit_parts["cavity"] = row["cavity_roi"]["pass"]
    if fit_parts["cavity"] is None:
        missing.append(f"cavity reference: {row['cavity_roi'].get('reason')}")
    row["cavity_volume"] = cavity_reading_on(image, w, ref["valid"], ref["label"], level, spacing)
    row["preservation"] = preservation(image, ref["pre"], ids, ref["A"], ref["F"], ref["alpha"], rule,
                                       valid=ref["valid"], unknown=unknown_of(ref, ids))
    if row["preservation"]["pass"] is None:
        missing.append("preservation region (A outside F) is empty")
    edit, valid = np.asarray(ref["F"], bool), np.asarray(ref["valid"], bool)
    row["descriptive"] = {"z_gradient_F": KM.z_gradient(image, edit & valid),
                          "z_gradient_valid": KM.z_gradient(image, valid),
                          "seam_band_mae_to_pre": mae(image, ref["pre"], (np.asarray(ref["alpha"]) > 0)
                                                      & (np.asarray(ref["alpha"]) < 1) & np.asarray(ref["A"], bool)),
                          "id3_outside_F": row["preservation"]["id3_outside_F"],
                          "f_p99_in_F": None if not (edit & valid).any() else float(
                              np.percentile(np.asarray(f_scale(image, level), np.float64)[edit & valid], 99))}
    row["fit_parts"] = fit_parts
    values = list(fit_parts.values())
    row["fit"] = False if any(v is False for v in values) else (None if any(v is None for v in values) else True)
    row["safety"] = row["preservation"]["pass"]
    row["missing"] = missing
    return row


# --------------------------------------------------------------------------------------------------- Q14 ----

def q14_matrix(images, labels, region, edit, level, spacing, rule):
    """Card §8.3: S[i][j] = mean of image i on generated ID 3 of mask j minus its mean on mask j's generated
    background rim {1 < d <= 3 mm} (``pair_values``' contrast), margins g_i = S_ii - max_{j != i} S_ij; discriminates
    only when every g_i > 0 (ties do not); NA for empty / identical masks, empty rims or missing values. Also EXP020's
    ``pair_values`` and ``swapped_check`` on the same arrays. ``images``/``labels`` are dicts keyed by seed."""
    seeds = sorted(images)
    if sorted(labels) != seeds or len(seeds) < 2:
        raise ValueError("Q14 needs the same seeds (>= 2) for images and masks")
    region, edit = np.asarray(region, bool), np.asarray(edit, bool)
    km = {"dark_f": rule["dark_f"]}
    values = {(i, j): KM.pair_values(images[i], labels[j], region, edit, level, spacing, km)
              for i in seeds for j in seeds}
    masks = {j: (np.asarray(labels[j]) == RET_ID) & region for j in seeds}
    rims = {j: KG.shell_of(masks[j], region & (np.asarray(labels[j]) == 0), spacing) if masks[j].any()
            else np.zeros(region.shape, bool) for j in seeds}
    matrix = [[values[(i, j)]["id3_shell_contrast"] for j in seeds] for i in seeds]
    reasons = []
    if any(not masks[j].any() for j in seeds):
        reasons.append("EMPTY_MASK")
    if any(masks[j].any() and not rims[j].any() for j in seeds):
        reasons.append("EMPTY_RIM")
    if any(np.array_equal(masks[a], masks[b]) for k, a in enumerate(seeds) for b in seeds[k + 1:]):
        reasons.append("IDENTICAL_MASKS")
    if any(v is None for row in matrix for v in row):
        reasons.append("MISSING_VALUE")
    margins, winners = [], []
    for k, row in enumerate(matrix):
        if any(v is None for v in row):
            margins.append(None)
            winners.append(None)
            continue
        others = [v for j, v in enumerate(row) if j != k]
        margins.append(float(row[k] - max(others)))
        top = max(row)
        winners.append([seeds[j] for j, v in enumerate(row) if v == top])
    na = bool(reasons)
    discriminates = None if na else all(g > 0 for g in margins)
    pair_rows = {f"{i}|{j}": values[(i, j)] for i in seeds for j in seeds}
    return {"seeds": seeds, "S": matrix, "margins": margins, "winning_columns": winners,
            "mask_voxels": {str(j): int(masks[j].sum()) for j in seeds},
            "mask_components": {str(j): int(components(masks[j])[1]) for j in seeds},
            "rim_voxels": {str(j): int(rims[j].sum()) for j in seeds},
            "status": "NA" if na else "OK", "na_reasons": reasons, "discriminates": discriminates,
            "pair_values": pair_rows,
            "swapped_check": KM.swapped_check(values),
            "id1_dark_dice_in_F": {f"{i}|{j}": values[(i, j)]["id1_dark_dice_in_F"] for i in seeds for j in seeds}}


# ---------------------------------------------------------------------------------------- interventions ----

def _sign(value):
    return None if value is None else (1 if value > 0 else -1 if value < 0 else 0)


def _part(delta, mask):
    mean = _mean(delta, mask)
    return {"voxels": int(np.asarray(mask, bool).sum()), "mean_delta": mean, "sign": _sign(mean)}


def uv_reading(image_a, image_b, ids_a, ids_b, region, edit, *, real_ret=None, spacing=(1.0, 1.0, 1.0),
               boundary_mm=1.0):
    """Card §8.4: a = (i, 44), b = (i, 11), delta = X_a - X_b; U = ID 3 only in a, V = ID 3 only in b (inside
    ``region``). Mean delta on U (expected > 0) and V (expected < 0), split boundary (<= ``boundary_mm`` from the other
    mask's ID 3) / deep, inside / outside F, inside / outside the real rET (oracle only). Both sets must hold data to
    read the two signs."""
    region = np.asarray(region, bool)
    ma, mb = (np.asarray(ids_a) == RET_ID) & region, (np.asarray(ids_b) == RET_ID) & region
    u, v = ma & ~mb, mb & ~ma
    delta = np.asarray(image_a, np.float64) - np.asarray(image_b, np.float64)

    def near(mask):
        if not mask.any():
            return np.zeros(mask.shape, bool)
        return ndimage.distance_transform_edt(~mask, sampling=spacing) <= float(boundary_mm) + KG.EPS

    edit = np.asarray(edit, bool)
    out = {}
    for name, part, other in (("U", u, mb), ("V", v, ma)):
        close = near(other)
        split = {"all": _part(delta, part), "boundary": _part(delta, part & close), "deep": _part(delta, part & ~close),
                 "in_F": _part(delta, part & edit), "outside_F": _part(delta, part & ~edit)}
        if real_ret is not None:
            ret = np.asarray(real_ret, bool)
            split.update(in_real_ret=_part(delta, part & ret), outside_real_ret=_part(delta, part & ~ret))
        out[name] = split
    mu, mv = out["U"]["all"]["mean_delta"], out["V"]["all"]["mean_delta"]
    out["expected_direction"] = None if mu is None or mv is None else bool(mu > 0 and mv < 0)
    out["status"] = "OK" if out["expected_direction"] is not None else (
        "U_AND_V_EMPTY" if mu is None and mv is None else "U_EMPTY" if mu is None else "V_EMPTY")
    return out


def label_field(label_raw, codec):
    """The continuous decoder field of ID 3 before the decision: channel 3 of ``class_separated_rgb``; the gray level
    (skimage weights after mapping to [0, 1]) of ``scalar_id_over_max_rgb`` (card: scalar = gray level only)."""
    raw = np.asarray(label_raw, np.float64)
    if raw.ndim != 4 or raw.shape[0] != 3:
        raise ValueError("label_raw must be [3, Z, Y, X]")
    if codec == CLASS_SEPARATED:
        return raw[2]
    if codec == SCALAR:
        return np.tensordot(RGB2GRAY, np.clip((raw + 1.0) / 2.0, 0.0, 1.0), axes=1)
    raise ValueError(f"unknown codec {codec!r}")


def noise_swap_reading(raw_a, raw_b, ids_a, ids_b, region, codec):
    """Card §8.4, image noise changed with the label noise fixed: change of the ID 3 field, voxels changing ID and the
    2 x 2 ID 3 matrix [[neither, only b], [only a, both]] inside ``region``."""
    region = np.asarray(region, bool)
    change = np.abs(label_field(raw_a, codec) - label_field(raw_b, codec))
    a3, b3 = (np.asarray(ids_a) == RET_ID) & region, (np.asarray(ids_b) == RET_ID) & region
    return {"field": "id3_channel" if codec == CLASS_SEPARATED else "gray_level",
            "field_change_mean": _mean(change, region),
            "field_change_max": float(change[region].max()) if region.any() else None,
            "voxels_changing_id": int(((np.asarray(ids_a) != np.asarray(ids_b)) & region).sum()),
            "id3_matrix": [[int((~a3 & ~b3 & region).sum()), int((~a3 & b3).sum())],
                           [int((a3 & ~b3).sum()), int((a3 & b3).sum())]],
            "matrix_rows": "a = (44, j) has ID 3: no / yes", "matrix_columns": "b = (11, j) has ID 3: no / yes"}


def stream_independence(image_changed, image_base, region, *, repeat=None, original=None, same_device=True):
    """SELF16 (card §8.4): the image change when only the label noise changes (``image_changed`` vs ``image_base``),
    against the numerical floor measured by repeating the same input (``repeat`` vs ``original``). A measurement:
    WARN only, never a gate; NA without a repeat or across devices (CROSS_DEVICE)."""
    region = np.asarray(region, bool)
    change = np.abs(np.asarray(image_changed, np.float64) - np.asarray(image_base, np.float64))
    out = {"change_max": float(change[region].max()) if region.any() else None, "change_mae": _mean(change, region)}
    if repeat is None or original is None or not same_device:
        return {**out, "floor_max": None, "within_floor": None,
                "status": "NA_CROSS_DEVICE" if repeat is not None and original is not None else "NA_NO_REPEAT"}
    floor = np.abs(np.asarray(repeat, np.float64) - np.asarray(original, np.float64))
    floor_max = float(floor[region].max()) if region.any() else None
    within = None if out["change_max"] is None or floor_max is None else bool(out["change_max"] <= floor_max)
    status = "NA_EMPTY_REGION" if within is None else ("OK" if within else "WARN")
    return {**out, "floor_max": floor_max, "within_floor": within, "status": status}


def scenario_reading(image, ids, ref, k_mask, rule):
    """One PRE-only scenario output (card §8.4 "Đường chỉ PRE"): ID 1 volume and its overlap with K, darkness in K,
    ID 3 presence and volume, MAE(RAW, PRE) outside F. Never scored against the real POST (alternative scenario)."""
    ids, image = np.asarray(ids), _vol(image, "image", np.float64)
    a_mask, edit, spacing = np.asarray(ref["A"], bool), np.asarray(ref["F"], bool), ref["spacing"]
    k = np.asarray(k_mask, bool)
    id1 = (ids == CAVITY_ID) & a_mask
    f = np.asarray(f_scale(image, ref["level"]), np.float64)
    ml = voxel_ml(spacing)
    return {"id1_ml": float(id1.sum()) * ml, "id1_k_dice": KM.dice(id1, k & a_mask),
            "id1_inside_K_fraction": float((id1 & k).sum()) / int(id1.sum()) if id1.any() else None,
            "K_covered_by_id1_fraction": float((id1 & k).sum()) / int(k.sum()) if k.any() else None,
            "L_in_K": _mean(f, k & a_mask), "L_in_id1": _mean(f, id1),
            "id3_present": bool((ids == RET_ID).any()), "id3_ml": float((ids == RET_ID).sum()) * ml,
            "mae_outside_F": mae(image, ref["pre"], a_mask & ~edit), "finite": bool(np.isfinite(image).all())}


def scenario_pair(image_a, ids_a, image_b, ids_b, region):
    """Two scenario outputs with the same noise: label changes, image MAE and whether both outputs are identical
    (an output invariant to the prompt or K = missing control evidence)."""
    region = np.asarray(region, bool)
    same = bool(np.array_equal(image_a, image_b) and np.array_equal(ids_a, ids_b))
    return {"voxels_changing_id": int(((np.asarray(ids_a) != np.asarray(ids_b)) & region).sum()),
            "image_mae": mae(image_a, image_b, region), "identical": same,
            "flag": "NO_CONTROL_EVIDENCE" if same else None}


def k_shape_reading(ref):
    """Card §8.4: how far the cell-shaped K_obs is from K0 and K1s (Dice and voxels outside each other)."""
    out = {}
    k_obs = np.asarray(ref["K_obs"], bool)
    for name in ("K0", "K1s"):
        k = np.asarray(ref[name], bool)
        out[name] = {"dice_with_K_obs": KM.dice(k_obs, k), "K_obs_outside": int((k_obs & ~k).sum()),
                     "outside_K_obs": int((k & ~k_obs).sum()), "voxels": int(k.sum())}
    out["K_obs_voxels"] = int(k_obs.sum())
    return out


def change_reading(image_a, ids_a, image_b, ids_b, ref):
    """Shortcut and h-flip readings: an intervened output ``a`` against its reference output ``b`` (same seeds and
    condition otherwise): image MAE on A, inside F and outside F, MAE(RAW, PRE) outside F of both, ID changes and the
    ID 3 volumes."""
    a_mask, edit = np.asarray(ref["A"], bool), np.asarray(ref["F"], bool)
    ml = voxel_ml(ref["spacing"])
    return {"image_mae_A": mae(image_a, image_b, a_mask), "image_mae_F": mae(image_a, image_b, a_mask & edit),
            "image_mae_outside_F": mae(image_a, image_b, a_mask & ~edit),
            "mae_to_pre_outside_F": {"intervened": mae(image_a, ref["pre"], a_mask & ~edit),
                                     "reference": mae(image_b, ref["pre"], a_mask & ~edit)},
            "voxels_changing_id": int(((np.asarray(ids_a) != np.asarray(ids_b)) & a_mask).sum()),
            "id3_ml": {"intervened": float((np.asarray(ids_a) == RET_ID).sum()) * ml,
                       "reference": float((np.asarray(ids_b) == RET_ID).sum()) * ml},
            "id3_present": {"intervened": bool((np.asarray(ids_a) == RET_ID).any()),
                            "reference": bool((np.asarray(ids_b) == RET_ID).any())}}


# ----------------------------------------------------------------------------------------------- decision ----

def _arm_status(rows, arm, aliases, seeds):
    """``(per_seed, problems)``: the fit and safety verdicts of an arm per seed pair (P1 and N1 together)."""
    keyed, problems = {}, []
    for row in rows:
        if row.get("arm") != arm or row.get("kind") != "capacity":
            continue
        key = (row["alias"], tuple(row["seeds"]))
        if key in keyed:
            problems.append(f"duplicate {key}")
        keyed[key] = row
    missing = [(a, s) for a in aliases for s in seeds if (a, tuple(s)) not in keyed]
    if missing:
        problems.append(f"missing outputs {missing}")
    if any(not r.get("finite") for r in keyed.values()):
        problems.append("a non-finite output")
    per_seed = {}
    if not problems:
        for s in seeds:
            fits = [keyed[(a, tuple(s))]["fit"] for a in aliases]
            safes = [keyed[(a, tuple(s))]["safety"] for a in aliases]
            per_seed["|".join(str(v) for v in s)] = {
                "fit": False if False in fits else (None if None in fits else True),
                "safety": False if False in safes else (None if None in safes else True)}
    return per_seed, problems


def _all(values):
    values = list(values)
    return False if False in values else (None if None in values or not values else True)


def capacity_reading(rows, q14, *, aliases=("P1", "N1"), seeds=((11, 11), (22, 22), (33, 33)), blocked=None,
                     flags=()):
    """Card §8.3 "Đọc kết quả" for FULL16 against SELF16 (``q14``: arm -> the ROI ``q14_matrix``). Precedence in the
    module docstring (item 9). Never PROMOTE."""
    arms = {}
    technical = [blocked] if blocked else []
    for arm in ("FULL16", "SELF16"):
        per_seed, problems = _arm_status(rows, arm, aliases, seeds)
        technical += [f"{arm}: {p}" for p in problems]
        fit = _all(v["fit"] for v in per_seed.values()) if per_seed else None
        safety = _all(v["safety"] for v in per_seed.values()) if per_seed else None
        q = (q14 or {}).get(arm)
        arms[arm] = {"per_seed": per_seed, "fit_3of3": fit, "safety_3of3": safety,
                     "passes": bool(fit is True and safety is True),
                     "q14_status": None if q is None else q["status"],
                     "q14_discriminates": None if q is None else q["discriminates"]}
    head = {"arms": arms, "flags": sorted(set(flags)), "promote": False, "scope": SCOPE,
            "never_promote": "card §8.3: no PROMOTE from a two-patient test"}

    def out(decision, reason):
        return {"decision": decision, "reason": reason, **head}

    if technical:
        return out("BLOCKED", "; ".join(technical))
    full, self_ = arms["FULL16"], arms["SELF16"]
    if full["safety_3of3"] is False:
        return out("REJECT", "FULL16 fails safety (preservation outside F or EDIT) on at least one seed pair")
    if full["fit_3of3"] is None or full["safety_3of3"] is None:
        return out("INCONCLUSIVE", "FULL16: a missing reference (fit or safety not evaluable)")
    if full["fit_3of3"] is False:
        return out("CAPACITY_FAIL", "FULL16 does not fit 3/3 seed pairs")
    if self_["fit_3of3"] is None or self_["safety_3of3"] is None:
        return out("INCONCLUSIVE", "SELF16 control: a missing reference")
    if not self_["passes"]:
        return out("FIT_DIFFERENCE_ONLY", "FULL16 passes fit and safety 3/3, SELF16 does not: a fit difference only "
                                          "(no Q14 advantage read)")
    if full["q14_discriminates"] is None:
        return out("INCONCLUSIVE", "both arms pass; FULL16's Q14 is NA (missing discriminating sample)")
    if full["q14_discriminates"] is False:
        return out("BOTH_PASS_NO_SPECIFIC_ADVANTAGE", "both arms pass; FULL16 does not discriminate in Q14")
    if self_["q14_discriminates"] is None:
        return out("INCONCLUSIVE", "both arms pass, FULL16 discriminates; SELF16's Q14 is NA (insufficient data)")
    if self_["q14_discriminates"] is True:
        return out("BOTH_PASS_NO_SPECIFIC_ADVANTAGE", "both arms pass and both discriminate in Q14")
    return out("FULL16_PAIRING_SIGNAL", "both arms pass; FULL16 discriminates 3/3 in Q14, SELF16 does not (two TRAIN "
                                        "patients, one training seed: capacity only)")
