"""EXP-2026-020 rev 2 (card ``experiments/registry/EXP-2026-020.md``, "Frozen evaluation before run"): readings and
the capacity decision, CPU only.

Images are on the export's [0, 1] scale (outputs are not clamped); the cavity guard reads f = (I - mu) / (brain - mu)
with the case's PRE level, r2's scenario scale (``skeleton_test.f_scale``). Components are 26-connected; reference
components are matched one to one with generated components by the largest overlap, so a merged generated component
matches at most one reference component and the others are misses. Thresholds are the card's engineering choices,
locked in ``configs/experiments/EXP-2026-020.json`` before the run, not clinical thresholds. Two TRAIN patches: no
population statistics, no generalization. Outputs are keyed by (case, refiner noise seed, K1 base seed): the six
primary outputs of an arm have noise seed = base seed in {11, 22, 33}; the others are descriptive. Nothing here names
a patient.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .k1_joint_refine_geometry import CAVITY_ID, FULL, RET_ID, shell_of
from .skeleton_test import f_scale

ARMS = ("base", "read", "joint")
DECISION_SEEDS = (11, 22, 33)
ALIASES = ("P1", "N1")
DECISIONS = ("BLOCKED", "INCONCLUSIVE_CAPACITY_INPUT", "IMAGE_REGRESSION", "CAPACITY_JOINT_PASS",
             "LABEL_ONLY_CAPACITY", "CAPACITY_FAIL")
COMPARISONS = ("NO_JOINT_IMAGE_GAIN", "MASK_READOUT_SUFFICIENT", "JOINT_IMAGE_GAIN", "JOINT_LABEL_GAIN_ONLY")
NO_CAVITY = "BASE_NO_CAVITY_IN_PATCH"
GUARD_NA = (NO_CAVITY, "CAVITY_ROI_TOO_SMALL", "BASE_CAVITY_FAILURE")


def _image(value, name):
    array = np.asarray(value, np.float64)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3 or not array.size:
        raise ValueError(f"{name} must be a nonempty [Z, Y, X] volume")
    return array


def _mean(image, region):
    region = np.asarray(region, bool)
    return float(image[region].mean()) if region.any() else None


def mae(a, b, region):
    """Mean absolute difference over ``region``; None when the region is empty."""
    return _mean(np.abs(_image(a, "a") - _image(b, "b")), region)


def z_gradient(image, region):
    """Mean |I[z + 1] - I[z]| over neighbouring voxel pairs with both voxels in ``region`` (descriptive)."""
    image, region = _image(image, "image"), np.asarray(region, bool)
    pairs = region[1:] & region[:-1]
    return float(np.abs(image[1:] - image[:-1])[pairs].mean()) if pairs.any() else None


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int((a & b).sum()) / total


# ------------------------------------------------------------------------------------------------ guards ----

def base_guard(image, base, post, edit, valid, base_mae, rule):
    """Card "Giữ nền": outside F the image equals the base exactly; MAE to POST on the valid patch <= 1.05 x D-base's
    MAE of the same base seed. Also the out-of-[0, 1] share and the z gradient (descriptive)."""
    image, base, post = _image(image, "image"), _image(base, "base"), _image(post, "post")
    edit, valid = np.asarray(edit, bool), np.asarray(valid, bool)
    outside = ~edit
    exact = bool(np.array_equal(image[outside], base[outside]))
    max_abs = float(np.abs(image[outside] - base[outside]).max()) if outside.any() else 0.0
    value = mae(image, post, valid)
    bound = float(rule["mae_ratio_max"]) * float(base_mae)
    passed = bool(exact and value is not None and value <= bound)
    return {"outside_F_exact": exact, "outside_F_max_abs": max_abs, "mae_to_post": value, "base_mae_to_post": base_mae,
            "mae_bound": bound, "pass": passed,
            "out_of_unit_range_fraction": float(((image < 0) | (image > 1))[valid].mean()),
            "z_gradient_F": z_gradient(image, edit & valid), "z_gradient_valid": z_gradient(image, valid)}


def cavity_reading(image, cavity, rim, level):
    """C20-R2-04: L = mean f over the cavity ROI (W ∩ patch ∩ valid), the rim's mean f and kappa = rim - L (positive
    when the cavity is darker), with the region sizes (the 50-voxel floor is applied by ``cavity_status``)."""
    f = np.asarray(f_scale(_image(image, "image"), level), np.float64)
    cavity, rim = np.asarray(cavity, bool), np.asarray(rim, bool)
    mean_c, mean_r = _mean(f, cavity), _mean(f, rim)
    return {"cavity_voxels": int(cavity.sum()), "rim_voxels": int(rim.sum()), "L": mean_c, "rim_mean_f": mean_r,
            "kappa": None if mean_c is None or mean_r is None else mean_r - mean_c}


def cavity_status(base_reading, rule, *, case_status=None):
    """The base's cavity status (scored at D-G, before training): ``BASE_NO_CAVITY_IN_PATCH`` for a case whose
    K_oracle misses the patch, ``CAVITY_ROI_TOO_SMALL`` when the ROI or the rim holds < 50 voxels,
    ``BASE_CAVITY_FAILURE`` unless L_base <= 0.5 and kappa_base >= 0.3, else ``BASE_VALID``."""
    if case_status == NO_CAVITY:
        return NO_CAVITY
    floor = int(rule["cavity_min_voxels"])
    if base_reading["cavity_voxels"] < floor or base_reading["rim_voxels"] < floor:
        return "CAVITY_ROI_TOO_SMALL"
    if base_reading["L"] <= float(rule["base_cavity_max_L"]) and base_reading["kappa"] >= float(
            rule["base_cavity_min_kappa"]):
        return "BASE_VALID"
    return "BASE_CAVITY_FAILURE"


def cavity_guard(out_reading, base_reading, rule, *, case_status=None):
    """Card "Rào chắn khoang": with a valid base, L_final - L_base <= 0.15 and kappa_final >= 0.9 kappa_base.
    Otherwise NA (``pass`` None) with the base's status; BASE_CAVITY_FAILURE is never the refiner's regression."""
    status = cavity_status(base_reading, rule, case_status=case_status)
    row = {"base_status": status, "L_increase": None, "kappa_fraction": None}
    if status != "BASE_VALID":
        return {**row, "status": status, "pass": None}
    increase = out_reading["L"] - base_reading["L"]
    kappa_ok = out_reading["kappa"] >= float(rule["min_kappa_fraction"]) * base_reading["kappa"]
    passed = bool(increase <= float(rule["max_L_increase"]) and kappa_ok)
    return {**row, "L_increase": increase, "kappa_fraction": out_reading["kappa"] / base_reading["kappa"],
            "status": "PASS" if passed else "FAIL", "pass": passed}


def region_report(image, base, post, alpha, edit, valid, cavity, rim, level):
    """Card "Báo theo vùng": MAE, L and the cavity-rim contrast for the alpha = 1 core, the band 0 < alpha < 1, outside
    F and the whole valid patch. MAE goes to the composed target base + alpha (POST - base) (POST in the core, the
    base outside F); the band is never compared directly with POST."""
    image, base, post = _image(image, "image"), _image(base, "base"), _image(post, "post")
    alpha = np.asarray(alpha, np.float64)
    edit, valid = np.asarray(edit, bool), np.asarray(valid, bool)
    cavity, rim = np.asarray(cavity, bool), np.asarray(rim, bool)
    target = base + alpha * (post - base)
    f = np.asarray(f_scale(image, level), np.float64)
    regions = {"core": edit & (alpha >= 1.0) & valid, "band": edit & (alpha < 1.0) & valid,
               "outside_F": ~edit & valid, "patch": valid}
    out = {}
    for name, region in regions.items():
        mean_c, mean_r = _mean(f, cavity & region), _mean(f, rim & region)
        out[name] = {"voxels": int(region.sum()), "mae_to_composed_target": mae(image, target, region),
                     "mae_to_post": None if name == "band" else mae(image, post, region),
                     "cavity_voxels": int((cavity & region).sum()), "rim_voxels": int((rim & region).sum()),
                     "L": mean_c, "rim_mean_f": mean_r,
                     "contrast": None if mean_c is None or mean_r is None else mean_r - mean_c}
    return out


# ------------------------------------------------------------------------------------------------ labels ----

def match_components(reference_masks, predicted):
    """One-to-one matching by the largest overlap (ties: lower reference, then lower generated index).

    Returns ``(rows, labelled, count)``: one row per reference mask with the matched generated component (or None),
    the overlap, recall and component Dice; ``labelled`` are the 26-connected generated components."""
    predicted = np.asarray(predicted, bool)
    labelled, count = ndimage.label(predicted, structure=FULL)
    pairs = []
    for i, mask in enumerate(reference_masks):
        mask = np.asarray(mask, bool)
        ids, overlaps = np.unique(labelled[mask], return_counts=True)
        pairs += [(-int(n), i, int(j)) for j, n in zip(ids, overlaps) if j > 0]
    used_ref, used_pred, matched = set(), set(), {}
    for negative, i, j in sorted(pairs):
        if i not in used_ref and j not in used_pred:
            used_ref.add(i)
            used_pred.add(j)
            matched[i] = (j, -negative)
    rows = []
    for i, mask in enumerate(reference_masks):
        size = int(np.asarray(mask, bool).sum())
        if i in matched:
            j, overlap = matched[i]
            generated = int((labelled == j).sum())
            rows.append({"generated_component": j, "overlap": overlap, "recall": overlap / size,
                         "component_dice": 2.0 * overlap / (size + generated), "generated_voxels": generated})
        else:
            rows.append({"generated_component": None, "overlap": 0, "recall": 0.0, "component_dice": 0.0,
                         "generated_voxels": 0})
    return rows, labelled, count


def label_reading(labels, reference, valid, components, component_masks, spacing, rule, edit=None):
    """Positive case: ID 3 Dice on the valid patch (expert ID 3 outside F counts as missed: the output holds the
    scaffold there), precision, volumes, false positives over the valid patch, and the one-to-one component matching;
    ``pass`` = Dice >= 0.70 and every eligible component with recall >= 0.5 and component Dice >= 0.5."""
    labels, reference = np.asarray(labels), np.asarray(reference)
    valid = np.asarray(valid, bool)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    predicted, truth = (labels == RET_ID) & valid, (reference == RET_ID) & valid
    hit = int((predicted & truth).sum())
    rows, labelled, count = match_components([np.asarray(m, bool) & valid for m in component_masks], predicted)
    touching = set(np.unique(labelled[truth]).tolist()) - {0}
    per_component = []
    for meta, match in zip(components, rows):
        ok = bool(match["recall"] >= float(rule["component_recall_min"])
                  and match["component_dice"] >= float(rule["component_dice_min"]))
        per_component.append({"component": meta["component"], "eligible": meta["eligible"], **match,
                              "pass": ok if meta["eligible"] else None})
    eligible = [row for row in per_component if row["eligible"]]
    value = dice(predicted, truth)
    passed = bool(value is not None and value >= float(rule["id3_dice_min"]) and eligible
                  and all(row["pass"] for row in eligible))
    out = {"id3_dice": value, "id3_precision": hit / int(predicted.sum()) if predicted.any() else None,
           "id3_voxel_recall": hit / int(truth.sum()) if truth.any() else None,
           "predicted_id3_voxels": int(predicted.sum()), "reference_id3_voxels": int(truth.sum()),
           "predicted_id3_ml": float(predicted.sum()) * voxel_ml, "reference_id3_ml": float(truth.sum()) * voxel_ml,
           "id3_fp_voxels": int((predicted & ~truth).sum()), "id3_fp_ml": float((predicted & ~truth).sum()) * voxel_ml,
           "generated_components": int(count), "false_components": int(count - len(touching)),
           "components": per_component, "pass": passed}
    if edit is not None:
        out["reference_id3_outside_F_missed"] = int((truth & ~np.asarray(edit, bool)).sum())
    return out


def component_image(image, post, components, component_masks, shells, rule):
    """Card "Ảnh tại mảnh nhỏ": per eligible component, the signed contrast of the output between the fixed reference
    voxels and their fixed shell must share POST's sign with magnitude 0.5-1.5 x POST's; MAE inside the component is
    reported. Components that are not eligible are NA (never used as evidence)."""
    image, post = _image(image, "image"), _image(post, "post")
    rows = []
    for meta, mask, shell in zip(components, component_masks, shells):
        mask, shell = np.asarray(mask, bool), np.asarray(shell, bool)
        if not meta["eligible"]:
            rows.append({"component": meta["component"], "status": "NA", "pass": None})
            continue
        out = float(image[mask].mean() - image[shell].mean())
        ref = float(post[mask].mean() - post[shell].mean())
        ratio = abs(out) / abs(ref)
        ok = bool(out * ref > 0 and float(rule["contrast_ratio_min"]) <= ratio <= float(rule["contrast_ratio_max"]))
        rows.append({"component": meta["component"], "status": "PASS" if ok else "FAIL", "pass": ok,
                     "output_contrast": out, "post_contrast": ref, "magnitude_ratio": ratio,
                     "same_sign": bool(out * ref > 0), "mae_in_component": float(np.abs(image[mask] - post[mask]).mean()),
                     "groups": {"bbox_in_plane_lt_3mm": meta["group_bbox_in_plane_lt_3mm"],
                                "in_plane_thickness_lt_3mm": meta["group_in_plane_thickness_lt_3mm"]}})
    eligible = [row for row in rows if row["status"] != "NA"]
    return {"components": rows, "pass": bool(eligible) and all(row["pass"] for row in eligible)}


def negative_reading(labels, valid, spacing, rule):
    """Negative case: generated ID 3 voxels in the patch <= 10 per seed (the pilot's level); volume and components."""
    labels = np.asarray(labels)
    predicted = labels == RET_ID
    count = ndimage.label(predicted, structure=FULL)[1]
    voxels = int(predicted.sum())
    return {"id3_voxels": voxels, "id3_ml": voxels * float(np.prod(spacing)) / 1000.0, "id3_components": int(count),
            "id3_voxels_in_valid": int((predicted & np.asarray(valid, bool)).sum()),
            "pass": voxels <= int(rule["negative_id3_voxels_max"])}


def class_agreement(labels, reference, weak_cavity, valid):
    """Descriptive: ID 2 Dice with the expert's ID 2, ID 1 overlap with the rule-derived weak cavity (not ground truth)."""
    labels, reference, valid = np.asarray(labels), np.asarray(reference), np.asarray(valid, bool)
    return {"id2_dice_expert": dice((labels == 2) & valid, (reference == 2) & valid),
            "id1_dice_weak_cavity_rule_derived": dice((labels == CAVITY_ID) & valid, np.asarray(weak_cavity, bool) & valid)}


def score_output(*, alias, arm, noise_seed, base_seed, image, labels, base, base_mae, post, reference, valid, edit,
                 alpha, cavity, rim, level, components, component_masks, shells, spacing, rule, case_status=None):
    """Every reading of one output (case x arm x refiner noise seed x K1 base seed) from its saved arrays."""
    image = _image(image, "image")
    primary = noise_seed == base_seed and base_seed in DECISION_SEEDS if arm != "base" else base_seed in DECISION_SEEDS
    head = {"alias": alias, "arm": arm, "noise_seed": None if noise_seed is None else int(noise_seed),
            "base_seed": int(base_seed), "primary": bool(primary)}
    if not np.isfinite(image).all():
        return {**head, "finite": False}
    out = cavity_reading(image, cavity, rim, level)
    base_read = cavity_reading(base, cavity, rim, level)
    row = {**head, "finite": True,
           "base_guard": base_guard(image, base, post, edit, valid, base_mae, rule),
           "cavity": out, "base_cavity": base_read,
           "cavity_guard": cavity_guard(out, base_read, rule, case_status=case_status),
           "regions": region_report(image, base, post, alpha, edit, valid, cavity, rim, level),
           "classes": class_agreement(labels, reference, cavity, valid)}
    if alias == "P1":
        row["labels"] = label_reading(labels, reference, valid, components, component_masks, spacing, rule, edit=edit)
        row["image_at_components"] = component_image(image, post, components, component_masks, shells, rule)
    else:
        row["negative"] = negative_reading(labels, valid, spacing, rule)
    return row


# ------------------------------------------------------------------------------------------ pairing check ----

def pair_values(image, labels, valid, edit, level, spacing, rule):
    """Pair readings that depend on the generated mask (used by the swapped-mask check): the image contrast between
    generated ID 3 and its 1-3 mm shell (generated background), and the Dice of generated ID 1 with the dark voxels
    (f < dark_f) inside F."""
    image, labels = _image(image, "image"), np.asarray(labels)
    valid, edit = np.asarray(valid, bool), np.asarray(edit, bool)
    generated = (labels == RET_ID) & valid
    contrast = None
    if generated.any():
        shell = shell_of(generated, valid & (labels == 0), spacing)
        if shell.any():
            contrast = float(image[generated].mean() - image[shell].mean())
    f = np.asarray(f_scale(image, level), np.float64)
    dark = (f < float(rule["dark_f"])) & edit & valid
    return {"id3_shell_contrast": contrast, "id1_dark_dice_in_F": dice((labels == CAVITY_ID) & edit & valid, dark)}


def swapped_check(values):
    """``values[(image_seed, mask_seed)]`` -> reading. A reading discriminates when for every image seed its true
    pair beats every swapped pair; otherwise it is not used to conclude about pairing (card "Kiểm âm")."""
    seeds = sorted({a for a, _ in values})
    out = {}
    for name in ("id3_shell_contrast", "id1_dark_dice_in_F"):
        verdicts = []
        for a in seeds:
            true = values[(a, a)][name]
            swapped = [values[(a, b)][name] for b in seeds if b != a]
            if true is None or any(v is None for v in swapped) or not swapped:
                verdicts.append(None)
            else:
                verdicts.append(bool(true > max(swapped)))
        out[name] = {"per_image_seed": dict(zip(seeds, verdicts)),
                     "discriminates": bool(verdicts) and all(v is True for v in verdicts),
                     "status": "NA" if any(v is None for v in verdicts) else "OK"}
    return out


def output_agreement(a, b, edit, valid):
    """Descriptive (C20-R2-02): how far two refiner outputs agree inside F ∩ valid: the label agreement fraction, the
    Dice of their ID 3, and the mean absolute difference of their images and residuals."""
    region = np.asarray(edit, bool) & np.asarray(valid, bool)
    la, lb = np.asarray(a["labels"]), np.asarray(b["labels"])
    return {"voxels": int(region.sum()),
            "labels_equal_fraction": float((la == lb)[region].mean()) if region.any() else None,
            "id3_dice": dice((la == RET_ID) & region, (lb == RET_ID) & region),
            "image_mae": mae(a["image"], b["image"], region), "residual_mae": mae(a["residual"], b["residual"], region)}


# ------------------------------------------------------------------------------------------------ decision ----

def _rows(rows, arm):
    """The six primary outputs of an arm keyed by (case, seed); duplicates and missing ones are listed."""
    out, problems = {}, []
    for row in rows:
        if row.get("arm") != arm or not row.get("primary"):
            continue
        key = (row["alias"], row["base_seed"])
        if row["base_seed"] not in DECISION_SEEDS or (arm != "base" and row.get("noise_seed") != row["base_seed"]):
            problems.append(f"not primary {key}")
        if key in out:
            problems.append(f"duplicate {key}")
        out[key] = row
    missing = [(a, s) for a in ALIASES for s in DECISION_SEEDS if (a, s) not in out]
    return out, problems, missing


def arm_decision(rows, arm, *, blocked=None, inconclusive=None):
    """The card's capacity label for one arm, read top down (primary outputs only: noise seed = base seed in
    11/22/33). A cavity guard that is NA never fails; NA in all six outputs adds CAVITY_GUARD_UNEVALUATED."""
    if blocked:
        return {"arm": arm, "decision": "BLOCKED", "reason": blocked, "flags": []}
    if inconclusive:
        return {"arm": arm, "decision": "INCONCLUSIVE_CAPACITY_INPUT", "reason": inconclusive, "flags": []}
    keyed, problems, missing = _rows(rows, arm)
    if problems or missing:
        return {"arm": arm, "decision": "BLOCKED", "reason": f"failed or missing outputs {missing or problems}",
                "flags": []}
    if not all(row["finite"] for row in keyed.values()):
        return {"arm": arm, "decision": "BLOCKED", "reason": "a non-finite output", "flags": []}
    guards = {f"{a}|s{s}": {"base": row["base_guard"]["pass"], "cavity": row["cavity_guard"]["pass"],
                            "cavity_status": row["cavity_guard"]["status"]} for (a, s), row in keyed.items()}
    flags = ["CAVITY_GUARD_UNEVALUATED"] if all(v["cavity"] is None for v in guards.values()) else []
    base_failures = sorted(k for k, v in guards.items() if v["cavity_status"] == "BASE_CAVITY_FAILURE")
    image_kept = all(v["base"] and v["cavity"] is not False for v in guards.values())
    label_ok = [keyed[("P1", s)]["labels"]["pass"] for s in DECISION_SEEDS]
    negative_ok = [keyed[("N1", s)]["negative"]["pass"] for s in DECISION_SEEDS]
    image_ok = [keyed[("P1", s)]["image_at_components"]["pass"] for s in DECISION_SEEDS]
    parts = {"guards": guards, "guards_pass": image_kept, "base_cavity_failure": base_failures,
             "positive_label_pass": label_ok, "negative_pass": negative_ok, "positive_image_pass": image_ok,
             "label_part": all(label_ok) and all(negative_ok), "image_part": image_kept and all(image_ok)}
    if not image_kept:
        decision = "IMAGE_REGRESSION"
    elif all(label_ok) and all(negative_ok) and all(image_ok):
        decision = "CAPACITY_JOINT_PASS"
    elif all(label_ok) and all(negative_ok):
        decision = "LABEL_ONLY_CAPACITY"
    else:
        decision = "CAPACITY_FAIL"
    return {"arm": arm, "decision": decision, "flags": flags, **parts}


def compare_with_read(read, joint, rows):
    """Card "So với D-read" (C20-R2-05), read top down, exactly one label (neither arm is BLOCKED here):
    1. NO_JOINT_IMAGE_GAIN: D-joint is not CAPACITY_JOINT_PASS;
    2. MASK_READOUT_SUFFICIENT: D-read also passes the full pair gate and the guards at all 3 seeds;
    3. JOINT_IMAGE_GAIN: D-read fails the image evidence at >= 1 eligible component in >= 1 seed (every eligible
       complete component is checked, as in the pass gate; the card names P1's tiny piece);
    4. JOINT_LABEL_GAIN_ONLY: otherwise (D-read's image passes, its labels or guards fail)."""
    head = {"D-joint": joint["decision"], "D-read": read["decision"]}
    if joint["decision"] != "CAPACITY_JOINT_PASS":
        return {"label": COMPARISONS[0], **head}
    if read["decision"] == "CAPACITY_JOINT_PASS":
        return {"label": COMPARISONS[1], **head}
    keyed = _rows(rows, "read")[0]
    failed = sorted({(s, c["component"]) for s in DECISION_SEEDS
                     for c in keyed[("P1", s)]["image_at_components"]["components"] if c["pass"] is False})
    if failed:
        return {"label": COMPARISONS[2], **head, "read_failed_seed_components": [list(v) for v in failed]}
    return {"label": COMPARISONS[3], **head}


def run_reading(rows, *, blocked=None, inconclusive=None, flags=()):
    """Both arms' labels, the D-read comparison (one label) and the run's flags. A failed, missing or non-finite
    primary output of either arm makes the run BLOCKED (card: "lượt hỏng"); descriptive outputs never decide."""
    read = arm_decision(rows, "read", blocked=blocked, inconclusive=inconclusive)
    joint = arm_decision(rows, "joint", blocked=blocked, inconclusive=inconclusive)
    if not (blocked or inconclusive) and "BLOCKED" in (read["decision"], joint["decision"]):
        reason = "; ".join(f"D-{arm['arm']}: {arm['reason']}" for arm in (joint, read) if arm["decision"] == "BLOCKED")
        blocked = reason
        read = arm_decision(rows, "read", blocked=reason)
        joint = arm_decision(rows, "joint", blocked=reason)
    stopped = bool(blocked or inconclusive)
    return {"decision": joint["decision"], "D-joint": joint, "D-read": read,
            "comparison": None if stopped else compare_with_read(read, joint, rows),
            "flags": sorted(set(flags) | set(joint.get("flags", []))),
            "scope": "two TRAIN cases, oracle scaffold and oracle support S: capacity only; no PROMOTE, "
                     "no generalization, no population CI",
            "questions": {"1_keeps_K1_image_and_cavity": None if stopped else joint["guards_pass"],
                          "2_new_detailed_mask_and_small_rET_with_image": None if stopped
                          else {"label_part": joint["label_part"], "image_part": joint["image_part"]},
                          "3_without_POST_scaffold": "not answered here (D-SCENARIO)"}}
