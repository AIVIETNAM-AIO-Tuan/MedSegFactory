"""B6/B7 scoring of one generated pair and of a whole track (contract §5.2-§5.3; cards B6.3 and B7.3).

Three denominators are kept apart: Omega = F ∩ V (fit), the whole valid volume V (coverage damage of the F scope)
and the historical whole-grid-minus-M reading of the P1/N1 appendix. A NA caused by a missing reference stays in
the planned denominator and never counts as a pass; a NA because the output failed is a failure.
Every number is recomputed from saved arrays (``score_pair`` takes arrays only).
"""
from __future__ import annotations

import math

import numpy as np

from .. import k1_joint_refine_geometry as KG
from .. import k1_joint_refine_metrics as KM
from ..msf3d import metrics as MX
from ..skeleton_test import f_scale
from . import scope

RET, CAVITY = MX.RET_ID, MX.CAVITY_ID
SHIFTS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _f(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)


def _verdict(values):
    """False wins; any NA (None) leaves the verdict open; else True."""
    values = list(values)
    return False if any(v is False for v in values) else (None if any(v is None for v in values) else True)


def regions(ref):
    f, valid, alpha = np.asarray(ref["F"], bool), np.asarray(ref["valid"], bool), np.asarray(ref["alpha"], np.float32)
    a = np.asarray(ref["A"], bool)
    return {"omega": f & valid, "core": f & valid & (alpha >= 1), "band": f & valid & (alpha > 0) & (alpha < 1),
            "A_minus_F": a & ~f, "V_minus_F": valid & ~f}


def boundary_pairs(f_mask, valid):
    """6-neighbour voxel pairs that cross the F boundary with both voxels in V: (inside index, outside index)."""
    f_mask, valid = np.asarray(f_mask, bool), np.asarray(valid, bool)
    inside, outside = [], []
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, -1), slice(1, None)
        a, b = tuple(lo), tuple(hi)
        both = valid[a] & valid[b]
        cross_ab = both & f_mask[a] & ~f_mask[b]
        cross_ba = both & ~f_mask[a] & f_mask[b]
        idx = np.argwhere(cross_ab)
        inside.append(idx), outside.append(idx + np.eye(3, dtype=int)[axis])
        idx = np.argwhere(cross_ba)
        inside.append(idx + np.eye(3, dtype=int)[axis]), outside.append(idx)
    return np.concatenate(inside), np.concatenate(outside)


def boundary_step(image, pairs):
    """Mean |I(inside) - I(outside)| over the crossing pairs; NA without edges."""
    inside, outside = pairs
    if len(inside) == 0:
        return None
    image = np.asarray(image, np.float64)
    return float(np.abs(image[tuple(inside.T)] - image[tuple(outside.T)]).mean())


def mri_block(raw, edit, ref, rule, pairs=None):
    """§5.3.1: MAE to POST (Omega, core, band), MAE to PRE (A\\F, V\\F), p95, share changed > 0.10, mean, std,
    correlation and z gradient in Omega, and the F-boundary step of RAW, EDIT, PRE and POST on valid edges."""
    reg = regions(ref)
    post, pre = np.asarray(ref["post"], np.float32), np.asarray(ref["pre"], np.float32)
    out = {"mae_post": {k: MX.mae(raw, post, reg[k]) for k in ("omega", "core", "band")},
           "mae_post_edit": {k: MX.mae(edit, post, reg[k]) for k in ("omega", "core", "band")},
           "mae_pre": {k: MX.mae(raw, pre, reg[k]) for k in ("A_minus_F", "V_minus_F")},
           "voxels": {k: int(v.sum()) for k, v in reg.items()}}
    outside = reg["A_minus_F"]
    if outside.any():
        d = np.abs(np.asarray(raw, np.float64)[outside] - pre.astype(np.float64)[outside])
        out.update(p95_pre=float(np.percentile(d, 95)), share_changed=float((d > rule["changed_threshold"]).mean()))
    else:
        out.update(p95_pre=None, share_changed=None)
    omega = reg["omega"]
    if omega.any():
        r, p = np.asarray(raw, np.float64)[omega], post.astype(np.float64)[omega]
        out.update(mean=float(r.mean()), std=float(r.std()), post_mean=float(p.mean()), post_std=float(p.std()),
                   corr_post=float(np.corrcoef(r, p)[0, 1]) if r.std() > 0 and p.std() > 0 else None)
    out["z_gradient"] = {"omega": KM.z_gradient(raw, omega), "valid": KM.z_gradient(raw, np.asarray(ref["valid"]))}
    pairs = pairs if pairs is not None else boundary_pairs(ref["F"], ref["valid"])
    out["boundary"] = {"edges": len(pairs[0]), **{k: boundary_step(v, pairs) for k, v in (
        ("RAW", raw), ("EDIT", edit), ("PRE", pre), ("POST", post))}}
    return out


def cavity_block(raw, ids_roi, ref, rule):
    """§5.3.2: whole-volume cavity reading on W and its rim (inherited regions), Dice ID1 in Omega and the overlap
    of generated ID1 with the dark part of F (f <= dark_f)."""
    reading = MX.cavity_reading_on(raw, ref.get("W"), ref["valid"], ref["label"], ref["level"], ref["spacing"])
    check = MX.cavity_check(reading, rule["min_region_voxels"], rule["cavity_max_L"], rule["cavity_min_kappa"])
    omega = regions(ref)["omega"]
    f = np.asarray(f_scale(np.asarray(raw, np.float64), ref["level"]), np.float64)
    dark = (f <= rule["dark_f"]) & omega
    gen = (np.asarray(ids_roi) == CAVITY) & omega
    return {**check, "W_scope": "rule-derived weak cavity W, not an expert label",
            "id1_dice_omega": KM.dice(gen, (np.asarray(ref["label"]) == CAVITY) & omega),
            "id1_dark_dice": KM.dice(gen, dark), "id1_voxels": int(gen.sum()), "dark_voxels": int(dark.sum())}


def labels_block(ids_raw, ids_roi, ref):
    """§5.3.3: Dice per class in Omega (NA both empty, 0 one empty), V-coverage Dice with 0 outside F (the damage of
    the scope), the copy-Y_ref-in-Omega ceiling, uncovered reference volume per class and ID3 outside the scope."""
    label, valid = np.asarray(ref["label"]), np.asarray(ref["valid"], bool)
    f, a = np.asarray(ref["F"], bool), np.asarray(ref["A"], bool)
    unknown = MX.unknown_of(ref, label)
    omega = f & valid
    ml = MX.voxel_ml(ref["spacing"])
    ceiling = np.where(omega, label, 0)
    ids_roi, ids_raw = np.asarray(ids_roi), np.asarray(ids_raw)
    out = {"dice_omega": {}, "dice_V_scoped": {}, "dice_V_ceiling": {}, "uncovered_ml": {}, "empty_both": {}}
    for k in (1, 2, 3):
        gen_o, ref_o = (ids_roi == k) & omega, (label == k) & omega
        out["dice_omega"][str(k)] = KM.dice(gen_o, ref_o)
        out["empty_both"][str(k)] = bool(not gen_o.any() and not ref_o.any())
        out["dice_V_scoped"][str(k)] = KM.dice((ids_roi == k) & valid, (label == k) & valid)
        out["dice_V_ceiling"][str(k)] = KM.dice((ceiling == k) & valid, (label == k) & valid)
        out["uncovered_ml"][str(k)] = float(((label == k) & valid & ~f).sum()) * ml
    gen3 = ids_raw == RET
    out["id3_raw"] = {"outside_F": int((gen3 & ~f).sum()), "in_M": int((gen3 & unknown).sum()),
                      "outside_brain": int((gen3 & ~a).sum()), "total": int(gen3.sum())}
    out["ids_outside_F_raw"] = {str(k): int(((ids_raw == k) & ~f).sum()) for k in (1, 2, 3)}
    return out


def ret_block(ids_roi, ref, rule, pieces):
    """§5.3.4: the 14 original pieces (26-connected, before V) matched one-to-one inside Omega; voxel recall,
    precision, Dice, volume error, FP mL and FP components; positive pass = Dice >= 0.70 and every piece with
    reference voxels in Omega at recall and piece Dice >= 0.50; negative pass = <= 10 ID3 voxels in Omega."""
    label, valid = np.asarray(ref["label"]), np.asarray(ref["valid"], bool)
    omega = np.asarray(ref["F"], bool) & valid
    ml = MX.voxel_ml(ref["spacing"])
    pred, truth = (np.asarray(ids_roi) == RET) & omega, (label == RET) & omega
    hit = int((pred & truth).sum())
    masks, sizes = MX.piece_masks(label)
    if [p["voxels"] for p in pieces] != [int(s) for s in sizes]:
        raise ValueError("The reference piece table differs from the label")
    in_omega = [m & omega for m in masks]
    rows, labelled, count = KM.match_components(in_omega, pred)
    touching = set(np.unique(labelled[truth]).tolist()) - {0}
    fp_components = int(count) - len(touching)
    table = []
    for meta, m, match in zip(pieces, in_omega, rows):
        eligible = bool(m.any())
        ok = (None if not eligible else bool(match["recall"] >= rule["piece_recall_min"]
                                             and match["component_dice"] >= rule["piece_dice_min"]))
        table.append({"piece": meta["piece"], "voxels": meta["voxels"], "in_omega": int(m.sum()),
                      "cut_by_omega": int(meta["voxels"] - m.sum()), "eligible": eligible,
                      "recall": match["recall"] if eligible else None,
                      "piece_dice": match["component_dice"] if eligible else None,
                      "generated_voxels": match["generated_voxels"], "pass": ok})
    out = {"positive": bool(ref["positive"]), "voxels_generated": int(pred.sum()), "voxels_reference": int(truth.sum()),
           "recall": hit / int(truth.sum()) if truth.any() else None,
           "precision": hit / int(pred.sum()) if pred.any() else None,
           "dice": KM.dice(pred, truth), "volume_error_ml": float(int(pred.sum()) - int(truth.sum())) * ml,
           "fp_ml": float((pred & ~truth).sum()) * ml, "fp_components": fp_components,
           "generated_components": int(count), "pieces": table,
           **{k: v for k, v in MX.merges_splits(in_omega, pred).items() if k != "generated_components"}}
    if out["positive"]:
        eligible = [r for r in table if r["eligible"]]
        if not truth.any() or not eligible:
            out.update(status="MISSING_REFERENCE", pass_=None)
        else:
            dice_ok = out["dice"] is not None and out["dice"] >= rule["id3_dice_min"]
            out.update(status="SCORED", pass_=bool(dice_ok and all(r["pass"] for r in eligible)))
    else:
        out.update(status="SCORED", pass_=bool(out["voxels_generated"] <= rule["negative_false_id3_max"]))
    out["pass"] = out.pop("pass_")
    return out


def generated_contrast(raw, ids_roi, ref, rule):
    """Image contrast at the generated ID3 pieces (separate from the real landmarks): descriptive only."""
    omega = np.asarray(ref["F"], bool) & np.asarray(ref["valid"], bool)
    pred = (np.asarray(ids_roi) == RET) & omega
    if not pred.any():
        return {"pieces": 0, "contrast": [], "truncated": False}  # the same fields with 0 or n pieces
    background = omega & (np.asarray(ids_roi) == 0)
    labelled, count = MX.components(pred)
    rows = []
    for k in range(1, min(count, 50) + 1):
        m = labelled == k
        shell = KG.shell_of(m, background, ref["spacing"], inner_mm=rule["shell_mm"][0], outer_mm=rule["shell_mm"][1])
        rows.append({"voxels": int(m.sum()), "shell_voxels": int(shell.sum()),
                     "contrast": MX.piece_contrast(raw, m, shell) if shell.sum() >= rule["min_shell_voxels"] else None})
    return {"pieces": int(count), "contrast": rows, "truncated": count > 50}


def score_pair(*, raw, ids_raw, edit, ref, rule, out_of_range_fraction, pieces, history_alias=None, pairs=None):
    """Every §5.3 reading of one oracle24 pair and its verdicts (True / False / None)."""
    raw = np.asarray(raw, np.float32)
    ids_raw = np.asarray(ids_raw, np.uint8)
    f_mask = np.asarray(ref["F"], bool)
    ids_roi, label_valid = scope.ids_roi(ids_raw, f_mask)
    scope.require_scope(label_valid, ids_roi)
    finite = bool(np.isfinite(raw).all()) and bool(np.isfinite(edit).all())
    geometry = raw.shape == ids_raw.shape == f_mask.shape == np.shape(ref["post"])
    row = {"technical": bool(finite and geometry and np.isin(ids_raw, [0, 1, 2, 3]).all()),
           "out_of_range_fraction": _f(out_of_range_fraction)}
    if not row["technical"]:
        row.update(fit=False, safe=False, fit_safe=False, reason="non-finite or invalid output")
        return row
    row["edit_equals_pre_outside_F"] = bool(np.array_equal(np.asarray(edit)[~f_mask],
                                                           np.asarray(ref["pre"], np.float32)[~f_mask]))
    if not row["edit_equals_pre_outside_F"]:
        raise RuntimeError("EDIT differs from PRE outside F: software error")
    row["mri"] = mri_block(raw, edit, ref, rule, pairs)
    row["cavity"] = cavity_block(raw, ids_roi, ref, rule)
    row["labels"] = labels_block(ids_raw, ids_roi, ref)
    row["ret"] = ret_block(ids_roi, ref, rule, pieces)
    row["generated_contrast"] = generated_contrast(raw, ids_roi, ref, rule)
    row["preservation"] = MX.preservation(raw, ref["pre"], ids_raw, ref["A"], ref["F"], ref["alpha"], rule,
                                          valid=ref["valid"], unknown=MX.unknown_of(ref, ids_raw))
    parts = {"cavity": row["cavity"]["pass"], "id3": row["ret"]["pass"]}
    if history_alias == "P1" and ref.get("roi") is not None:
        landmark = MX.positive_roi(raw, ids_roi, ref, rule)
        row["landmarks_P1"] = landmark
        parts["landmarks_P1"] = _verdict(p["pass"] for p in landmark["pieces"].values()) \
            if landmark["landmarks_identified"] else None
    row["fit_parts"] = parts
    row["fit"] = _verdict(parts.values())
    row["safe"] = row["preservation"]["pass"]
    row["fit_safe"] = None if row["fit"] is None or row["safe"] is None else bool(row["fit"] and row["safe"])
    return row


def control_pre(ref, rule, pieces, pairs=None):
    """The cheap control: PRE copied unchanged and ID0 inside F (no rET); read with recall, never alone."""
    pre = np.asarray(ref["pre"], np.float32)
    ids = np.zeros(np.shape(pre), np.uint8)
    reg = regions(ref)
    return {"mae_post": {k: MX.mae(pre, ref["post"], reg[k]) for k in ("omega", "core", "band")},
            "labels": labels_block(ids, ids, ref)["dice_omega"], "ret": ret_block(ids, ref, rule, pieces),
            "boundary_pre": boundary_step(pre, pairs if pairs is not None else boundary_pairs(ref["F"], ref["valid"]))}


def appendix_p1n1(*, arm, history_alias, seeds, raw, ids_raw, ref, rule, out_of_range_fraction):
    """The historical P1/N1 scorer (``capacity_row`` on RAW and raw IDs), kept under its own field names."""
    return MX.capacity_row(arm=arm, alias=history_alias, seeds=seeds, image=raw, ids=ids_raw,
                           ref={**ref, "roi": ref.get("roi")}, rule=rule, out_of_range_fraction=out_of_range_fraction)


# ------------------------------------------------------------------------------------------- tracks ----

def rates(rows, planned):
    """§5.3.7: technical / planned, fit / technical, fit_safe / planned, and the people passing all seeds."""
    technical = [r for r in rows if r.get("technical")]
    fit = [r for r in technical if r.get("fit") is True]
    fit_safe = [r for r in technical if r.get("fit_safe") is True]
    people = {}
    for r in rows:
        people.setdefault(r["alias"], []).append(r)
    complete = len(rows) == planned
    return {"planned": planned, "attempted": len(rows), "technical": len(technical), "fit": len(fit),
            "fit_safe": len(fit_safe), "technical_rate": len(technical) / planned,
            "fit_rate": len(fit) / len(technical) if technical else None, "fit_safe_rate": len(fit_safe) / planned,
            "people_fit_all_seeds": sum(all(x.get("fit") is True for x in v) for v in people.values()),
            "people_fit_safe_all_seeds": sum(all(x.get("fit_safe") is True for x in v) for v in people.values()),
            "status": "COMPLETE" if complete else "INCOMPLETE"}


def per_person(rows, key=("mri", "mae_post", "omega")):
    """e(a, i) = mean over the three seeds of e(a, i, s); None when a seed is missing."""
    out = {}
    for r in rows:
        v = r
        for k in key:
            v = None if v is None else v.get(k)
        out.setdefault(r["alias"], []).append(v)
    return {a: (None if any(x is None for x in v) else float(np.mean(v))) for a, v in out.items()}


def bootstrap(d, strata, *, reps, seed, ci=0.95):
    """Paired bootstrap of the per-person mean: resample people within each stratum, keep the strata sizes; the
    percentile interval is descriptive (no p-value, no generalisation claim)."""
    names = sorted(d)
    if not names or any(d[a] is None for a in names):
        return {"status": "INCOMPLETE", "missing": [a for a in names if d[a] is None]}
    values = np.array([d[a] for a in names], np.float64)
    groups = {}
    for i, a in enumerate(names):
        groups.setdefault(strata[a], []).append(i)
    gen = np.random.Generator(np.random.PCG64(int(seed)))
    total = np.zeros(int(reps))
    for idx in groups.values():
        idx = np.asarray(idx)
        draw = gen.integers(0, len(idx), size=(int(reps), len(idx)))
        total += values[idx][draw].sum(axis=1)
    means = total / len(names)
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    by = {str(k): float(values[np.asarray(v)].mean()) for k, v in groups.items()}
    return {"status": "OK", "mean": float(values.mean()), "median": float(np.median(values)),
            "ci": [float(lo), float(hi)], "reps": int(reps), "seed": int(seed), "by_stratum": by,
            "improved": int((values < 0).sum()), "worsened": int((values > 0).sum()), "people": len(names),
            "worst": names[int(np.argmax(values))], "best": names[int(np.argmin(values))]}


def versus_pre(rows, controls, strata, score_cfg):
    """B6.3 / B7 alone: d(i) = e(arm, i) - e(PRE copy, i) on Omega (negative favours the arm)."""
    e = per_person(rows)
    d = {a: None if e.get(a) is None else e[a] - controls[a]["mae_post"]["omega"] for a in controls}
    out = bootstrap(d, strata, reps=score_cfg["bootstrap"], seed=score_cfg["bootstrap_seed"], ci=score_cfg["ci"])
    return {"d": d, **out}


def scenario_rows(image, ids_raw, pre_ref, k0, rule):
    """pre24: scenario response on K0 with the scoped label (never scored against a real POST)."""
    f_mask = np.asarray(pre_ref["F"], bool)
    ids_roi, label_valid = scope.ids_roi(np.asarray(ids_raw, np.uint8), f_mask)
    scope.require_scope(label_valid, ids_roi)
    reading = MX.scenario_reading(image, ids_roi, pre_ref, k0, rule)
    reading["ids_outside_F_raw"] = {str(k): int(((np.asarray(ids_raw) == k) & ~f_mask).sum()) for k in (1, 2, 3)}
    return reading
