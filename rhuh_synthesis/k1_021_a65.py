"""EXP-2026-021 r3, card A6.5: descriptive tables read from the saved, locked arrays of a run folder (CPU only).

``k1_021_run.score_folder`` calls ``case_tables`` for every variant and case of a run whose role table has the
feature "a65" and stores ``run_tables`` under ``diagnostics["a65"]``: the first scoring after phase CAPACITY and every
CPU rescoring run this same code on the same arrays. Generic over the variant names (EXP-2026-025 calls it for its
own arms); the read arms are the role table's ``controls``.

a. The boundary of each reference component, independent of the shell (P1, the three primary outputs). A2's
   one-to-one 26-connected matching (``k1_joint_refine_metrics.match_components``, called as ``label_reading`` calls
   it); T is the union of the reference ID 3 on valid; the matched generated component G of a reference component c
   is split into G∩c, G∩(T outside c) (another reference component: a sign of a wrong join) and G outside T (the
   true false positives). The false positives by reference label (ID 0, ID 2, other), by Euclidean distance to c with
   the real ZYX spacing (0 < d <= 1, 1 < d <= 3, d > 3 mm; the 1-3 mm band is distance only, without the ID 0
   condition) and their intersection with c's fixed ID 0 shell (the loss's shell when c is in H). A missing G keeps
   recall and Dice 0, precision NA. The unmatched generated components, the cut reference parts, the patch's false
   negatives apart, and the check that the false positives of every matched and unmatched component add up to the
   patch's, each component counted once. The scored region is never narrowed by the prediction.
   The trace (steps 25, 40, 50; argmax of the stored class probabilities on F ∩ valid, 26-connected): does the
   smallest eligible piece still share a generated component with its nearest reference part (the card's "mảnh 3 và
   phần số 2": on P1 the 3-voxel piece and the cut part 2, checked against the data here, never assumed), and is a
   piece without a component lost or split off. Step 50 decides; it must equal the final labels.
b. Swap tables per variant and case. Q14's 3 x 3 stays where 020's check stored it (``descriptive["swapped"]``, not
   recomputed here). Two 2 x 2 tables from the outputs already sampled, keyed by (noise, base): keep the base,
   a = (44, 44), b = (11, 44); keep the noise, a = (11, 11), b = (11, 44). ``pair_values`` as it is; per image the
   matched minus the swapped score; wins, losses, ties and NA; a metric whose voxel sets are the same for both masks
   is NA (not distinguishable); no credit when both images prefer the same labels.
c. U/V (P1, the same two pairs): M the generated ID 3 on F ∩ valid, U = M_a outside M_b, V = M_b outside M_a,
   delta = X_a - X_b (the export images, not clipped); |U|, |V|, mean_U(delta), mean_V(delta) and the difference
   U - V, NA (None, never 0) for an empty set. The expected direction is U positive and V negative; a positive
   difference alone is not it. A read arm on a fixed base has the same image twice: a delta other than exactly 0
   there is a technical error, never NA.
   The two parts of delta (card A6.5c, approved 14/12/2026), on the same U and V, a minus b: the base part
   dB = B_a - B_b from the verified bases of the two outputs' base seeds (``score_folder`` passes only bases whose
   file and patch SHA-256 match; never a base estimated from a clipped image) and the refiner part delta - dB, checked
   against alpha_a r_a - alpha_b r_b in F (zero outside F) from the saved residuals. Each part's means, difference and
   signs, NA for an empty set. On the pair that keeps the base, dB is exactly 0 and the change where labels flip is
   read there (``READ_HERE``). When the base changes, the refiner part responds to the base too: its sign only
   describes how the refiner compensates the base (``DESCRIBE_ONLY``), never a choice of architecture, never A2 or
   Q14. A read arm's image is its base, so its refiner part is exactly 0 on both pairs. A missing or unverified base,
   a missing residual or a refiner part that does not rebuild is a technical error, never NA.

A missing required output, a wrong key, a wrong grid or a broken trace is a technical error (``TECHNICAL_ERROR`` with
its problems, never NA); a readable table that cannot separate two masks is NA with its reason. Nothing here feeds the
loss, the checkpoint choice, a mask or the arm selection, and no threshold is added. Voxels are not independent
samples: no test statistic is computed. Two TRAIN patches, one training seed: descriptive only.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import k1_021_revisions as RV
from . import k1_component_loss as CL
from . import k1_joint_refine_geometry as KG
from . import k1_joint_refine_metrics as KM

PRIMARY = tuple(KM.DECISION_SEEDS)  # the primary outputs: noise = base seed in 11/22/33
PAIRS = {"keep_base": ((44, 44), (11, 44)), "keep_noise": ((11, 11), (11, 44))}  # card A6.5b: (a, b)
TRACE_STEPS = (25, 40, 50)
DECISIVE_STEP = 50
CARD_PART = 2  # card A6.5a "phần số 2": on P1 the cut reference part next to the 3-voxel piece (card A6.1)
BANDS = ("0<d<=1", "1<d<=3", "d>3")
METRICS = ("id3_shell_contrast", "id1_dark_dice_in_F")
NEEDED = ("image", "labels", "mask_probs", "edit")
TRACED = ("trace_steps", "trace_mask_probs")
EPS = KG.EPS
PART_TOLERANCE = 1e-5  # technical rebuild check of the refiner part: two images, each rebuilt from base + alpha * r
#   in float32 (``score_folder`` allows 1e-6 per image) against the same sum in float64; not a scientific threshold
UV_NOTE = ("card A6.5c: delta = the base part (B_a - B_b, verified bases) + the refiner part (delta - (B_a - B_b), "
           "checked against alpha * (r_a - r_b) in F). Read the change where labels flip on the pair that keeps the "
           "base (READ_HERE: base part exactly 0). When the base changes the refiner part responds to the base too: "
           "its sign only describes how the refiner compensates the base (DESCRIBE_ONLY); never a choice of "
           "architecture, never A2 or Q14")
NOTE = ("descriptive only (card A6.5): read from the locked arrays after the outputs were committed; never in the "
        "loss, the checkpoint choice, a mask or the arm selection; no threshold; voxels are not independent samples")


def _name(pair):
    noise, base = pair
    return f"n{int(noise)}_b{int(base)}"


def _sign(value):
    if value is None:
        return None
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def _role(meta):
    if meta.get("eligible"):
        return "piece"
    return "cut_part" if not meta.get("complete") else "not_eligible"


# ------------------------------------------------------------------------------------------- inputs ----

def _geometry(g, record):
    """The locked case arrays A6.5 reads, checked against each other: ``(geo, problems)``."""
    needed = ("label", "valid", "edit", "alpha", "components", "shells")
    missing = [name for name in needed if name not in g]
    if missing:
        return None, [f"the geometry lacks {missing}"]
    label = np.asarray(g["label"])
    shape = label.shape
    problems = []
    if label.ndim != 3:
        problems.append("the reference labels are not [Z, Y, X]")
    for name in ("valid", "edit", "alpha"):
        if np.asarray(g[name]).shape != shape:
            problems.append(f"the geometry's {name} is not on the case grid")
    components, shells = np.asarray(g["components"], bool), np.asarray(g["shells"], bool)
    if components.ndim != 4 or components.shape[1:] != shape or shells.shape != components.shape:
        problems.append("the reference components or shells are not on the case grid")
    metas = record.get("components") if isinstance(record, dict) else None
    if not isinstance(metas, list) or (components.ndim == 4 and len(metas) != components.shape[0]):
        problems.append("the case record's components differ from the component masks")
    spacing = record.get("spacing_zyx_mm") if isinstance(record, dict) else None
    try:
        spacing = tuple(float(s) for s in spacing)
    except (TypeError, ValueError):
        spacing = ()
    if len(spacing) != 3 or not all(np.isfinite(s) and s > 0 for s in spacing):
        problems.append("the case record has no valid ZYX spacing")
    if not isinstance(record, dict) or "level" not in record:
        problems.append("the case record has no level")
    if problems:
        return None, problems
    valid, edit = np.asarray(g["valid"], bool), np.asarray(g["edit"], bool)
    geo = {"shape": shape, "label": label, "valid": valid, "edit": edit, "alpha": np.asarray(g["alpha"], np.float32),
           "metas": metas, "raw_masks": list(components), "masks": [m & valid for m in components],
           "shells": list(shells), "spacing": spacing, "voxel_ml": float(np.prod(spacing)) / 1000.0,
           "level": record["level"], "truth": (label == KG.RET_ID) & valid}
    return geo, []


def _output_problems(out, geo, *, traced):
    """Keys, grid, label IDs, finite values and the trace of one saved output (``[]`` when readable)."""
    keys = NEEDED + (TRACED if traced else ())
    missing = [name for name in keys if name not in out]
    if missing:
        return [f"the output lacks {missing}"]
    shape, problems = geo["shape"], []
    image, labels, probs = np.asarray(out["image"]), np.asarray(out["labels"]), np.asarray(out["mask_probs"])
    if image.shape != shape or not np.isfinite(image).all():
        problems.append("the image is not a finite volume on the case grid")
    if labels.shape != shape or labels.dtype.kind not in "iu" or (labels.size and (labels.min() < 0 or labels.max() > 3)):
        problems.append("the labels are not IDs 0-3 on the case grid")
    if probs.shape != (4, *shape) or not np.isfinite(probs).all():
        problems.append("the class probabilities are not [4, Z, Y, X] on the case grid")
    if np.asarray(out["edit"]).shape != shape or not np.array_equal(np.asarray(out["edit"], bool), geo["edit"]):
        problems.append("the output's F differs from the locked geometry")
    if traced:
        steps = [int(s) for s in np.asarray(out["trace_steps"]).ravel().tolist()]
        trace = np.asarray(out["trace_mask_probs"])
        if any(step not in steps for step in TRACE_STEPS):
            problems.append(f"the trace lacks a step of {list(TRACE_STEPS)}")
        if trace.shape != (len(steps), 4, *shape) or not np.isfinite(trace).all():
            problems.append("the traced class probabilities are not [steps, 4, Z, Y, X] on the case grid")
    return problems


# -------------------------------------------------------------------------------------- a. the boundary ----

def _distances(target, spacing):
    """Euclidean distance (mm, real ZYX spacing) of every voxel to ``target`` (None when ``target`` is empty)."""
    if not target.any():
        return None
    return ndimage.distance_transform_edt(~target, sampling=spacing)


def band_masks(distance_mm):
    """Card A6.5a's distance bands of Euclidean distances in mm to a component: {band: bool array} for 0 < d <= 1,
    1 < d <= 3 and d > 3, each bound with the tolerance of the loss's shell (``KG.shell_of``: 1 < d <= 3, plus
    ``KG.EPS``), so a voxel at exactly 1 mm (a face neighbour at 1 mm spacing) is in the first band and never in the
    shell. A distance of 0 (inside the component) is in no band."""
    d = np.asarray(distance_mm, np.float64)
    return {"0<d<=1": (d > 0.0) & (d <= 1.0 + EPS), "1<d<=3": (d > 1.0 + EPS) & (d <= 3.0 + EPS),
            "d>3": d > 3.0 + EPS}


def _false_positives(fp, geo, distance, shell):
    """Size, reference labels, distance bands and fixed-shell intersection of a set of false-positive voxels."""
    n = int(fp.sum())
    ids = geo["label"][fp].astype(np.int64)
    out = {"voxels": n, "ml": n * geo["voxel_ml"],
           "reference_labels": {"id0": int((ids == 0).sum()), "id2": int((ids == KG.OEDEMA_ID).sum()),
                                "other": int(((ids != 0) & (ids != KG.OEDEMA_ID)).sum())}}
    if distance is None:
        out.update(distance_bands=None, distance_min_mm=None, distance_max_mm=None)
    else:
        d = distance[fp]  # > 0: a false positive lies outside T, so outside the component
        out.update(distance_bands={band: int(mask.sum()) for band, mask in band_masks(d).items()},
                   distance_min_mm=float(d.min()) if n else None, distance_max_mm=float(d.max()) if n else None)
    if shell is not None:
        out["in_fixed_id0_shell"] = int((fp & shell).sum())
    return out


def _overlaps(region, geo, skip=None):
    return [{"component": int(meta["component"]), "voxels": int((region & mask).sum())}
            for k, (meta, mask) in enumerate(zip(geo["metas"], geo["masks"])) if k != skip and (region & mask).any()]


def boundary(out, geo, loss_components):
    """Card A6.5a for one P1 output: every reference component with its matched generated component split, the
    unmatched generated components, the patch's false positives and negatives, and the sum check."""
    labels = np.asarray(out["labels"])
    valid, truth = geo["valid"], geo["truth"]
    predicted = (labels == KG.RET_ID) & valid
    rows, labelled, count = KM.match_components(geo["masks"], predicted)  # exactly as A2's label_reading
    probs3 = np.asarray(out["mask_probs"], np.float64)[KG.RET_ID]
    components, matched = [], {}
    for i, (meta, mask, shell, match) in enumerate(zip(geo["metas"], geo["masks"], geo["shells"], rows)):
        number = int(meta["component"])
        entry = {"component": number, "role": _role(meta), "voxels": int(mask.sum()), "eligible": bool(meta["eligible"]),
                 "complete": bool(meta["complete"]), "generated_component": match["generated_component"],
                 "generated_voxels": int(match["generated_voxels"]), "overlap": int(match["overlap"]),
                 "recall": float(match["recall"]), "dice": float(match["component_dice"]),
                 "generated_voxels_at_component": int((predicted & mask).sum()),
                 "id3_probability_mean": float(probs3[mask].mean()) if mask.any() else None,
                 "fixed_shell_voxels": int(np.asarray(shell, bool).sum()), "shell_in_loss": number in loss_components}
        j = match["generated_component"]
        if j is None:
            entry.update(precision=None, split=None, false_positive=None, reason="NO_MATCHED_COMPONENT")
        else:
            G = labelled == j
            matched[int(j)] = number
            fp = G & ~truth
            entry.update(precision=int((G & mask).sum()) / int(G.sum()), reason=None,
                         split={"in_component": int((G & mask).sum()), "in_other_reference": int((G & truth & ~mask).sum()),
                                "other_reference_components": _overlaps(G, geo, skip=i), "false_positive": int(fp.sum())},
                         false_positive=dict(_false_positives(fp, geo, _distances(mask, geo["spacing"]),
                                                              np.asarray(shell, bool)), distance_to="this component"))
        components.append(entry)
    to_truth = _distances(truth, geo["spacing"])
    unmatched = []
    for j in range(1, int(count) + 1):
        if j in matched:
            continue
        G = labelled == j
        unmatched.append({"generated_component": j, "voxels": int(G.sum()), "in_reference": int((G & truth).sum()),
                          "reference_components": _overlaps(G, geo),
                          "false_positive": dict(_false_positives(G & ~truth, geo, to_truth, None),
                                                 distance_to="the nearest reference ID 3")})
    patch_fp = int((predicted & ~truth).sum())
    matched_fp = sum(int(((labelled == j) & ~truth).sum()) for j in matched)
    unmatched_fp = sum(u["false_positive"]["voxels"] for u in unmatched)
    fn = truth & ~predicted
    return {"patch": {"generated_id3_voxels": int(predicted.sum()), "reference_id3_voxels": int(truth.sum()),
                      "true_positive_voxels": int((predicted & truth).sum()),
                      "false_positive": _false_positives(predicted & ~truth, geo, to_truth, None),
                      "false_negative_voxels": int(fn.sum()), "false_negative_ml": int(fn.sum()) * geo["voxel_ml"],
                      "generated_components": int(count), "matched_components": len(matched),
                      "unmatched_components": len(unmatched)},
            "components": components, "unmatched_generated": unmatched,
            "fp_sum_check": {"patch_fp_voxels": patch_fp, "matched_fp_voxels": matched_fp,
                             "unmatched_fp_voxels": unmatched_fp, "equal": matched_fp + unmatched_fp == patch_fp,
                             "each_component_once": len(matched) + len(unmatched) == int(count)}}


def merge_pair(geo):
    """Which piece and part the trace check of card A6.5a reads: the smallest eligible piece and the reference
    component nearest to it (real ZYX spacing), both unique, the part checked against the card's number."""
    eligible = sorted((int(mask.sum()), k) for k, (meta, mask) in enumerate(zip(geo["metas"], geo["masks"]))
                      if meta["eligible"])
    if not eligible:
        return {"status": "NOT_IDENTIFIED", "reason": "NO_ELIGIBLE_PIECE"}
    if len(eligible) > 1 and eligible[0][0] == eligible[1][0]:
        return {"status": "AMBIGUOUS", "reason": "two eligible pieces share the smallest size"}
    size, p = eligible[0]
    distance = _distances(geo["masks"][p], geo["spacing"])
    others = sorted((float(distance[mask].min()), k) for k, mask in enumerate(geo["masks"]) if k != p and mask.any())
    if not others:
        return {"status": "NOT_IDENTIFIED", "reason": "NO_OTHER_REFERENCE_COMPONENT",
                "piece": int(geo["metas"][p]["component"]), "piece_voxels": size}
    nearest, q = others[0]
    out = {"piece": int(geo["metas"][p]["component"]), "piece_voxels": size,
           "part": int(geo["metas"][q]["component"]), "part_voxels": int(geo["masks"][q].sum()),
           "part_role": _role(geo["metas"][q]), "distance_mm": nearest,
           "next_nearest": None if len(others) < 2 else {"component": int(geo["metas"][others[1][1]]["component"]),
                                                         "distance_mm": others[1][0]},
           "card_part": CARD_PART,
           "rule": ("the smallest eligible piece and the reference component nearest to it (card A6.1: step 25 joins the "
                    "small piece to the neighbouring part; A6.5a names part 2)")}
    if len(others) > 1 and others[1][0] - nearest <= EPS:
        return {**out, "status": "AMBIGUOUS", "reason": "two reference components are equally near the piece"}
    if out["part"] != CARD_PART:
        return {**out, "status": "AMBIGUOUS", "reason": f"the nearest reference component is {out['part']}, the card "
                                                        f"names part {CARD_PART}"}
    return {**out, "status": "IDENTIFIED", "reason": None}


def _merge_state(labelled, piece, part):
    piece_ids = set(np.unique(labelled[piece]).tolist()) - {0}
    part_ids = set(np.unique(labelled[part]).tolist()) - {0}
    if not piece_ids:
        return "PIECE_LOST", piece_ids, part_ids
    if piece_ids & part_ids:
        return "MERGED", piece_ids, part_ids
    return ("SEPARATE" if part_ids else "SEPARATE_PART_ABSENT"), piece_ids, part_ids


def trace_merge(out, geo, pair):
    """Card A6.5a, the trace: at steps 25, 40 and 50 the generated ID 3 (argmax of the stored class probabilities on
    F ∩ valid, 26-connected). Per eligible piece the reference components that share its generated component; for the
    identified pair a state: MERGED (one generated component overlaps both), SEPARATE (split off; the part has its
    own component), SEPARATE_PART_ABSENT (the part has no generated ID 3) or PIECE_LOST (no generated ID 3 on the
    piece), with A2's one-to-one match of the piece at that step. Step 50 decides; it must equal the final labels."""
    steps = [int(s) for s in np.asarray(out["trace_steps"]).ravel().tolist()]
    probs = np.asarray(out["trace_mask_probs"])
    region = geo["edit"] & geo["valid"]
    identified = pair.get("status") == "IDENTIFIED"
    index = {int(meta["component"]): k for k, meta in enumerate(geo["metas"])}
    entries, problems, last = [], [], None
    for step in TRACE_STEPS:
        id3 = (np.argmax(probs[steps.index(step)], axis=0) == KG.RET_ID) & region
        rows, labelled, count = KM.match_components(geo["masks"], id3)
        pieces = []
        for k, (meta, mask) in enumerate(zip(geo["metas"], geo["masks"])):
            if not meta["eligible"]:
                continue
            ids = set(np.unique(labelled[mask]).tolist()) - {0}
            shared = sorted(int(geo["metas"][m]["component"]) for m, other in enumerate(geo["masks"])
                            if m != k and ids & (set(np.unique(labelled[other]).tolist()) - {0}))
            pieces.append({"component": int(meta["component"]), "generated_components": sorted(ids),
                           "shares_with_reference": shared, "a2_recall": float(rows[k]["recall"]),
                           "a2_generated_voxels": int(rows[k]["generated_voxels"])})
        entry = {"step": step, "generated_components": int(count), "pieces": pieces}
        if identified:
            p, q = index[pair["piece"]], index[pair["part"]]
            state, piece_ids, part_ids = _merge_state(labelled, geo["masks"][p], geo["masks"][q])
            entry["pair"] = {"state": state, "piece_generated_components": sorted(piece_ids),
                             "part_generated_components": sorted(part_ids),
                             "piece_a2_recall": float(rows[p]["recall"]),
                             "piece_a2_generated_voxels": int(rows[p]["generated_voxels"])}
        entries.append(entry)
        last = id3
    final = (np.asarray(out["labels"]) == KG.RET_ID) & region  # outside F the labels are the scaffold's, not traced
    same = bool(np.array_equal(final, last))
    if not same:
        problems.append(f"the trace at step {DECISIVE_STEP} differs from the final labels on F ∩ valid")
    decisive = entries[-1].get("pair", {}).get("state") if identified else None
    return {"steps": entries, "decisive_step": DECISIVE_STEP, "decisive_state": decisive,
            "step50_equals_final_labels": same,
            "na_reason": None if identified else f"pair {pair.get('status')}: {pair.get('reason')}"}, problems


# -------------------------------------------------------------------------------------- b. swap tables ----

def _label_sets(labels, geo):
    """The label-dependent voxel sets of each ``pair_values`` metric (the image only adds the dark voxels)."""
    labels = np.asarray(labels)
    generated = (labels == KG.RET_ID) & geo["valid"]
    shell = KG.shell_of(generated, geo["valid"] & (labels == 0), geo["spacing"]) if generated.any() else None
    return {"id3_shell_contrast": (generated, shell),
            "id1_dark_dice_in_F": ((labels == KG.CAVITY_ID) & geo["edit"] & geo["valid"],)}


def _same(a, b):
    return all((x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
               for x, y in zip(a, b))


def _na_reason(metric, sets):
    if metric == "id3_shell_contrast":
        return "NO_GENERATED_ID3" if not sets[0].any() else "EMPTY_ID0_SHELL"
    return "NO_ID1_AND_NO_DARK_VOXELS_IN_F"


def swap_table(outputs, geo, rule, a, b):
    """Card A6.5b: one 2 x 2 table (images a, b x labels a, b) of ``pair_values`` with per image the matched minus
    the swapped score and its outcome (WIN, LOSS, TIE or NA with a reason)."""
    absent = [_name(p) for p in (a, b) if p not in outputs]
    if absent:
        return {"a": _name(a), "b": _name(b), "status": "TECHNICAL_ERROR", "reason": f"missing output(s) {absent}"}
    values, cells = {}, []
    for x in (a, b):
        for y in (a, b):
            v = KM.pair_values(outputs[x]["image"], outputs[y]["labels"], geo["valid"], geo["edit"], geo["level"],
                               geo["spacing"], rule)
            values[(x, y)] = v
            cells.append({"image": _name(x), "labels": _name(y), "matched": x == y,
                          **{m: (None if v[m] is None else float(v[m])) for m in METRICS}})
    sets = {p: _label_sets(outputs[p]["labels"], geo) for p in (a, b)}
    metrics = {}
    for metric in METRICS:
        same = _same(sets[a][metric], sets[b][metric])
        images, counts, prefer = [], {"wins": 0, "losses": 0, "ties": 0, "na": 0}, []
        for x, other in ((a, b), (b, a)):
            own, swapped = values[(x, x)][metric], values[(x, other)][metric]
            row = {"image": _name(x), "matched": own, "swapped": swapped, "difference": None}
            if same:
                row.update(outcome="NA", reason="NOT_DISTINGUISHABLE")
            elif own is None or swapped is None:
                row.update(outcome="NA", reason=_na_reason(metric, sets[x if own is None else other][metric]))
            else:
                diff = float(own) - float(swapped)
                row.update(difference=diff, outcome="WIN" if diff > 0 else "LOSS" if diff < 0 else "TIE", reason=None)
            counts[{"WIN": "wins", "LOSS": "losses", "TIE": "ties", "NA": "na"}[row["outcome"]]] += 1
            prefer.append(None if row["outcome"] in ("NA", "TIE") else _name(x if row["outcome"] == "WIN" else other))
            images.append(row)
        both = prefer[0] if prefer[0] is not None and prefer[0] == prefer[1] else None
        outcomes = [row["outcome"] for row in images]
        metrics[metric] = {"images": images, **counts, "label_sets_identical": same,
                           "both_images_prefer": both,
                           "matched_beats_swapped_on_both": (None if "NA" in outcomes
                                                             else all(o == "WIN" for o in outcomes)),
                           "note": ("no credit: both images prefer the same labels (card A6.5b)" if both else None)}
    return {"a": _name(a), "b": _name(b), "status": "OK", "cells": cells, "metrics": metrics}


# ------------------------------------------------------------------------------------------- c. U and V ----

def _part_means(delta, u, v):
    """The means of one array on U and V, their difference and signs (NA = None for an empty set, never 0)."""
    mean_u = float(delta[u].mean()) if u.any() else None
    mean_v = float(delta[v].mean()) if v.any() else None
    return mean_u, mean_v, (None if mean_u is None or mean_v is None else mean_u - mean_v)


def _rebuild_problems(out, geo):
    """The residual and alpha the refiner part is checked with: present, finite and on the case grid."""
    found = []
    for name in ("residual", "alpha"):
        if name not in out:
            found.append(f"the output lacks its {name}")
        elif np.asarray(out[name]).shape != geo["shape"] or not np.isfinite(np.asarray(out[name])).all():
            found.append(f"the output's {name} is not a finite volume on the case grid")
    return found


def uv_table(outputs, geo, a, b, *, read_arm, bases):
    """Card A6.5c: U = M_a outside M_b, V = M_b outside M_a on F ∩ valid and the mean of delta = X_a - X_b on each,
    with delta's base part B_a - B_b (``bases``: base seed -> the verified base patch) and refiner part delta - (B_a -
    B_b). Returns ``(table, problems)``; a read arm on a fixed base must have delta exactly 0 and a read arm's refiner
    part must be exactly 0 on every pair."""
    name = {"a": _name(a), "b": _name(b)}
    absent = [_name(p) for p in (a, b) if p not in outputs]
    if absent:
        return {**name, "status": "TECHNICAL_ERROR", "reason": f"missing output(s) {absent}"}, [
            f"U/V {_name(a)} vs {_name(b)}: missing output(s) {absent}"]
    base_seeds = (int(a[1]), int(b[1]))
    unverified = sorted({s for s in base_seeds if s not in (bases or {})})
    unreadable = [f"{_name(p)}: {text}" for p in (a, b) for text in _rebuild_problems(outputs[p], geo)]
    if not unverified:
        unreadable += [f"base {s}: not a finite volume on the case grid" for s in sorted(set(base_seeds))
                       if np.asarray(bases[s]).shape != geo["shape"] or not np.isfinite(np.asarray(bases[s])).all()]
    if unverified or unreadable:
        reason = "; ".join(([f"no verified base for seed(s) {unverified}"] if unverified else []) + unreadable)
        return {**name, "status": "TECHNICAL_ERROR", "reason": reason}, [f"U/V {_name(a)} vs {_name(b)}: {reason}"]
    region = geo["edit"] & geo["valid"]
    ma = (np.asarray(outputs[a]["labels"]) == KG.RET_ID) & region
    mb = (np.asarray(outputs[b]["labels"]) == KG.RET_ID) & region
    u, v = ma & ~mb, mb & ~ma
    xa, xb = np.asarray(outputs[a]["image"]), np.asarray(outputs[b]["image"])
    delta = xa.astype(np.float64) - xb.astype(np.float64)
    ba, bb = (np.asarray(bases[s]) for s in base_seeds)
    base_part = ba.astype(np.float64) - bb.astype(np.float64)
    refiner_part = delta - base_part
    edit = geo["edit"]

    def moved(out):  # alpha * r in F, 0 outside: what the refiner adds to its base
        return np.where(edit, np.asarray(out["alpha"], np.float64) * np.asarray(out["residual"], np.float64), 0.0)

    rebuild = float(np.abs(refiner_part - (moved(outputs[a]) - moved(outputs[b]))).max()) if delta.size else 0.0
    mean_u, mean_v, difference = _part_means(delta, u, v)
    base_u, base_v, base_difference = _part_means(base_part, u, v)
    ref_u, ref_v, ref_difference = _part_means(refiner_part, u, v)
    fixed = base_seeds[0] == base_seeds[1]
    table = {**name, "status": "OK", "U_voxels": int(u.sum()), "V_voxels": int(v.sum()),
             "mean_U_delta": mean_u, "mean_V_delta": mean_v, "difference_U_minus_V": difference,
             "U_sign": _sign(mean_u), "V_sign": _sign(mean_v),
             "expected_direction": None if mean_u is None or mean_v is None else bool(mean_u > 0 and mean_v < 0),
             "na_reason": (None if mean_u is not None and mean_v is not None else "U_AND_V_EMPTY"
                           if mean_u is None and mean_v is None else "U_EMPTY" if mean_u is None else "V_EMPTY"),
             "fixed_base": fixed, "base_seeds": list(base_seeds),
             "mean_U_base": base_u, "mean_V_base": base_v, "difference_U_minus_V_base": base_difference,
             "U_sign_base": _sign(base_u), "V_sign_base": _sign(base_v),
             "mean_U_refiner": ref_u, "mean_V_refiner": ref_v, "difference_U_minus_V_refiner": ref_difference,
             "U_sign_refiner": _sign(ref_u), "V_sign_refiner": _sign(ref_v),
             "base_part_exactly_zero": bool(np.array_equal(ba, bb)),
             "refiner_part_exactly_zero": bool(not refiner_part.any()),
             "refiner_rebuild_max_abs": rebuild, "reading": "READ_HERE" if fixed else "DESCRIBE_ONLY"}
    problems = []
    if rebuild > PART_TOLERANCE:
        problems.append(f"U/V {_name(a)} vs {_name(b)}: the refiner part does not rebuild from alpha * (r_a - r_b) "
                        f"with the verified bases {list(base_seeds)} (max |error| {rebuild:.3g})")
    if fixed and not table["base_part_exactly_zero"]:
        problems.append(f"U/V {_name(a)} vs {_name(b)}: the fixed base {base_seeds[0]} gives a base part other than 0")
    if read_arm:
        own = bool(np.array_equal(xa, ba) and np.array_equal(xb, bb))
        table["read_arm_refiner_part_exactly_zero"] = own
        if not own:
            problems.append(f"U/V {_name(a)} vs {_name(b)}: a read arm's image differs from its verified base; its "
                            "refiner part must be exactly 0")
    if read_arm and fixed:
        zero = bool(np.array_equal(xa, xb))
        table["read_arm_delta_exactly_zero"] = zero
        if not zero:
            problems.append(f"U/V {_name(a)} vs {_name(b)}: a read arm on the fixed base {int(a[1])} has images that "
                            f"differ (max |delta| {float(np.abs(delta).max()):.3g}); its image must be the base")
    return table, problems


# --------------------------------------------------------------------------------------------- the case ----

def case_tables(outputs, g, record, *, alias, variant, rule, rule021, roles, bases):
    """Card A6.5 for one variant and case from its saved outputs (``outputs[(noise, base)]`` = the npz arrays), the
    locked geometry ``g``, the case record and ``bases`` (base seed -> the case's verified base patch; c's base part).
    P1 gets a, b and c; N1 gets b. ``rule021`` is the runner's interface (A6.5 adds no threshold)."""
    del rule021  # no threshold here (card A6.5)
    read_arm = variant in tuple(roles["controls"])
    head = {"variant": variant, "alias": alias, "read_arm": read_arm,
            "q14": {"stored_at": "descriptive.swapped", "key": f"{variant}|{alias}",
                    "note": "020's Q14 3 x 3 on the primary outputs, kept as it is (not recomputed here)"}}
    geo, problems = _geometry(g, record)
    if problems:
        return {**head, "status": "TECHNICAL_ERROR", "problems": problems, "boundary": None, "trace_merge": None,
                "swaps": None, "uv": None}
    readable = {}
    for pair in sorted(outputs):
        traced = alias == "P1" and int(pair[0]) == int(pair[1]) and int(pair[0]) in PRIMARY
        found = _output_problems(outputs[pair], geo, traced=traced)
        if found:
            problems += [f"{_name(pair)}: {text}" for text in found]
        else:
            readable[pair] = outputs[pair]
    required = sorted({(s, s) for s in PRIMARY} | {p for pair in PAIRS.values() for p in pair})
    problems += [f"{_name(pair)}: the output is missing" for pair in required if pair not in outputs]
    out = {**head, "swaps": {name: swap_table(readable, geo, rule, a, b) for name, (a, b) in PAIRS.items()}}
    if alias != "P1":
        skipped = {"status": "NOT_APPLICABLE", "reason": "card A6.5a and c: P1 only"}
        out.update(boundary=skipped, trace_merge=skipped, uv=skipped)
    else:
        try:
            loss = set(CL.case_selectors(geo["metas"], geo["raw_masks"], geo["shells"], geo["alpha"],
                                         geo["valid"])[1]["contrast_pieces"])
        except ValueError as error:
            loss = set()
            problems.append(f"the loss's selectors cannot be rebuilt: {error}")
        pair = merge_pair(geo)
        seeds, traces = {}, {}
        for seed in PRIMARY:
            key = (seed, seed)
            if key not in readable:
                seeds[str(seed)] = traces[str(seed)] = {"status": "TECHNICAL_ERROR", "reason": "missing or unreadable"}
                continue
            seeds[str(seed)] = {**boundary(readable[key], geo, loss), "noise": seed, "base": seed, "status": "OK"}
            if not seeds[str(seed)]["fp_sum_check"]["equal"] or not seeds[str(seed)]["fp_sum_check"][
                    "each_component_once"]:
                problems.append(f"{_name(key)}: the false positives of the components do not add up to the patch's")
            trace, found = trace_merge(readable[key], geo, pair)
            traces[str(seed)] = {**trace, "status": "TECHNICAL_ERROR" if found else "OK"}
            problems += [f"{_name(key)}: {text}" for text in found]
        out["boundary"] = {"loss_contrast_pieces": sorted(loss), "seeds": seeds}
        out["trace_merge"] = {"pair": pair, "seeds": traces}
        uv = {}
        for name, (a, b) in PAIRS.items():
            uv[name], found = uv_table(readable, geo, a, b, read_arm=read_arm, bases=bases)
            problems += found
        out["uv"] = uv
    out.update(status="TECHNICAL_ERROR" if problems else "OK", problems=problems)
    return out


# ---------------------------------------------------------------------------------------------- the run ----

def _boundary_rows(table):
    """One row per primary seed and eligible piece: the numbers the display and the pair changes read."""
    rows = []
    for seed, entry in sorted(((table.get("boundary") or {}).get("seeds") or {}).items()):
        if entry.get("status") != "OK":
            rows.append({"seed": int(seed), "status": entry.get("status")})
            continue
        for c in entry["components"]:
            if not c["eligible"]:
                continue
            fp = c["false_positive"] or {}
            bands = fp.get("distance_bands") or {}
            labels = fp.get("reference_labels") or {}
            rows.append({"seed": int(seed), "status": "OK", "component": c["component"], "voxels": c["voxels"],
                         "generated_voxels": c["generated_voxels"], "recall": c["recall"], "dice": c["dice"],
                         "precision": c["precision"], "in_other_reference": (c["split"] or {}).get("in_other_reference"),
                         "fp_voxels": fp.get("voxels"), "fp_id0": labels.get("id0"), "fp_id2": labels.get("id2"),
                         "fp_other": labels.get("other"), **{f"fp_{band}": bands.get(band) for band in BANDS},
                         "fp_in_fixed_id0_shell": fp.get("in_fixed_id0_shell"), "shell_in_loss": c["shell_in_loss"]})
    return rows


def _seed_patch(table):
    out = {}
    for seed, entry in sorted(((table.get("boundary") or {}).get("seeds") or {}).items()):
        if entry.get("status") != "OK":
            out[seed] = {"status": entry.get("status")}
            continue
        patch = entry["patch"]
        out[seed] = {"status": "OK", "fp_voxels": patch["false_positive"]["voxels"],
                     "fn_voxels": patch["false_negative_voxels"], "generated_components": patch["generated_components"],
                     "unmatched_components": patch["unmatched_components"],
                     "unmatched_fp_voxels": entry["fp_sum_check"]["unmatched_fp_voxels"],
                     "fp_sum_check_equal": entry["fp_sum_check"]["equal"]}
    return out


def _merge_summary(table):
    out = {}
    for seed, entry in sorted(((table.get("trace_merge") or {}).get("seeds") or {}).items()):
        if entry.get("status") == "TECHNICAL_ERROR" and "steps" not in entry:
            out[seed] = {"status": "TECHNICAL_ERROR"}
            continue
        out[seed] = {"status": entry.get("status"), "decisive_state": entry.get("decisive_state"),
                     "states": {str(s["step"]): (s.get("pair") or {}).get("state") for s in entry.get("steps", [])},
                     "na_reason": entry.get("na_reason")}
    return out


def _swap_summary(table):
    out = {}
    for name, swap in (table.get("swaps") or {}).items():
        if swap.get("status") != "OK":
            out[name] = {"status": swap.get("status"), "reason": swap.get("reason")}
            continue
        out[name] = {"status": "OK", **{m: {k: swap["metrics"][m][k] for k in ("wins", "losses", "ties", "na",
                                                                               "both_images_prefer",
                                                                               "matched_beats_swapped_on_both")}
                                        for m in METRICS}}
    return out


UV_SUMMARY = ("status", "reason", "U_voxels", "V_voxels", "mean_U_delta", "mean_V_delta", "difference_U_minus_V",
              "expected_direction", "na_reason", "read_arm_delta_exactly_zero", "reading", "base_seeds",
              "mean_U_base", "mean_V_base", "difference_U_minus_V_base", "mean_U_refiner", "mean_V_refiner",
              "difference_U_minus_V_refiner", "U_sign_refiner", "V_sign_refiner", "base_part_exactly_zero",
              "refiner_part_exactly_zero", "read_arm_refiner_part_exactly_zero", "refiner_rebuild_max_abs")


def _uv_summary(table):
    uv = table.get("uv") or {}
    if uv.get("status") == "NOT_APPLICABLE":
        return None
    return {name: {k: entry.get(k) for k in UV_SUMMARY if k in entry}
            for name, entry in uv.items() if isinstance(entry, dict)}


def _pair_changes(new, old):
    """Per primary seed and eligible piece, new minus old (generated size, false positives and their ID 2 part)."""
    before = {(r["seed"], r.get("component")): r for r in _boundary_rows(old) if r.get("status") == "OK"}
    rows, totals = [], {}
    for after in _boundary_rows(new):
        if after.get("status") != "OK" or (after["seed"], after["component"]) not in before:
            continue
        earlier = before[(after["seed"], after["component"])]
        row = {"seed": after["seed"], "component": after["component"]}
        for name in ("generated_voxels", "fp_voxels", "fp_id2", "fp_id0"):
            a, b = after.get(name), earlier.get(name)
            row[name] = {"old": b, "new": a, "change": None if a is None or b is None else a - b}
            if a is not None and b is not None:
                total = totals.setdefault(str(after["component"]), {}).setdefault(name, {"old": 0, "new": 0})
                total["old"] += b
                total["new"] += a
        rows.append(row)
    for parts in totals.values():
        for total in parts.values():
            total["change"] = total["new"] - total["old"]
    return {"status": "OK", "rows": rows, "totals_over_seeds": totals}


def run_tables(a65, *, roles, rule021):
    """Card A6.5 for the run: per variant the boundary rows (seed x eligible piece), the patch's false positives and
    negatives, the trace states, the swap counts and U/V; per diagnostic pair of the role table the changes of the
    boundary numbers; every technical problem with its variant and case; the full per-case tables."""
    del rule021  # no threshold here (card A6.5)
    problems, summary = [], {}
    for variant in roles["order"]:
        entry = {}
        for alias in KM.ALIASES:
            table = a65.get(f"{variant}|{alias}")
            if table is None:
                problems.append(f"{variant}|{alias}: no A6.5 table")
                continue
            problems += [f"{variant}|{alias}: {text}" for text in table.get("problems", [])]
            case = {"status": table.get("status"), "swaps": _swap_summary(table)}
            if alias == "P1":
                case.update(boundary=_boundary_rows(table), patch=_seed_patch(table), trace=_merge_summary(table),
                            uv=_uv_summary(table))
            entry[alias] = case
        summary[variant] = entry
    pairs = []
    for new, old in RV.diagnostics_of(roles)["pairs"]:
        a, b = a65.get(f"{new}|P1"), a65.get(f"{old}|P1")
        pairs.append({"new": new, "old": old, **(_pair_changes(a, b) if a and b else {"status": "MISSING_TABLE"})})
    return {"status": "TECHNICAL_ERROR" if problems else "OK", "problems": problems, "summary": summary,
            "pairs": pairs, "tables": {key: a65[key] for key in sorted(a65)}, "q14": "descriptive.swapped",
            "note": NOTE, "uv_note": UV_NOTE}


# ------------------------------------------------------------------------------------------- display ----

def display_tables(a65_run, rows, decision, *, rule, rule021, roles):
    """The notebook's view of a scored run (presentation of stored readings only; nothing here decides).

    ``images``: per variant, case and primary seed (one row per eligible piece on P1) the A2 decision and label, kappa
    and L with their gates, on P1 the ID 3 Dice, each piece's D_gen, D_real, ratio and sign against [min, max], its
    recall, Dice and generated voxels, the A6.5 false positives by distance band and reference class, the patch's false
    positives, false negatives and unmatched components; on N1 the ID 3 voxels against the maximum. ``swaps``: per
    variant, case, pair and metric the wins, losses, ties and NA. ``uv``: per variant and pair (P1) the U/V sizes,
    means, difference and direction, with the NA reason, and the base and refiner parts with the pair's reading
    (``READ_HERE`` on the kept base; ``DESCRIBE_ONLY`` when the base changes). ``denominators``: what each count is out of.
    ``problems``: every A6.5 technical error."""
    kappa_min, l_max = float(rule021["absolute_cavity_min_kappa"]), float(rule021["absolute_cavity_max_L"])
    low, high = float(rule["contrast_ratio_min"]), float(rule["contrast_ratio_max"])
    n1_max = int(rule["negative_id3_voxels_max"])
    summary = (a65_run or {}).get("summary") or {}
    images, swaps, uv = [], [], []
    for variant in roles["order"]:
        reading = (decision.get("variants") or {}).get(variant) or {}
        keyed = KM._rows(rows, variant)[0]
        p1 = (summary.get(variant) or {}).get("P1") or {}
        pieces = {(int(r["seed"]), r.get("component")): r for r in p1.get("boundary") or [] if r.get("status") == "OK"}
        patch = p1.get("patch") or {}
        for alias in KM.ALIASES:
            for seed in PRIMARY:
                row = keyed.get((alias, seed))
                head = {"variant": variant, "alias": alias, "seed": seed, "decision": reading.get("decision"),
                        "classification": reading.get("classification")}
                if row is None or not row.get("finite"):
                    images.append({**head, "note": "missing or non-finite output"})
                    continue
                absolute = row.get("cavity_absolute") or {}
                head.update(kappa=row["cavity"]["kappa"], kappa_min=kappa_min, L=row["cavity"]["L"], L_max=l_max,
                            cavity_absolute=absolute.get("status"))
                if alias != "P1":
                    images.append({**head, "n1_id3_voxels": (row.get("negative") or {}).get("id3_voxels"),
                                   "n1_max": n1_max})
                    continue
                seed_patch = patch.get(str(seed)) or {}
                head.update(p1_id3_dice=row["labels"]["id3_dice"], patch_fp=seed_patch.get("fp_voxels"),
                            patch_fn=seed_patch.get("fn_voxels"), unmatched=seed_patch.get("unmatched_components"),
                            a65=seed_patch.get("status"))
                found = False
                for c in row["image_at_components"]["components"]:
                    if c.get("status") == "NA":
                        continue
                    found = True
                    b = pieces.get((seed, c["component"]), {})
                    images.append({**head, "piece": c["component"], "piece_voxels": b.get("voxels"),
                                   "D_gen": c["output_contrast"], "D_real": c["post_contrast"],
                                   "ratio": c["magnitude_ratio"], "same_sign": c["same_sign"], "ratio_min": low,
                                   "ratio_max": high, "recall": b.get("recall"), "dice": b.get("dice"),
                                   "generated_voxels": b.get("generated_voxels"), "fp": b.get("fp_voxels"),
                                   **{f"fp_{band}": b.get(f"fp_{band}") for band in BANDS},
                                   "fp_id0": b.get("fp_id0"), "fp_id2": b.get("fp_id2"), "fp_other": b.get("fp_other"),
                                   "fp_in_fixed_id0_shell": b.get("fp_in_fixed_id0_shell")})
                if not found:
                    images.append({**head, "note": "no eligible piece"})
            for name, swap in (((summary.get(variant) or {}).get(alias) or {}).get("swaps") or {}).items():
                if swap.get("status") != "OK":
                    swaps.append({"variant": variant, "alias": alias, "pair": name, "status": swap.get("status"),
                                  "reason": swap.get("reason")})
                    continue
                for metric in METRICS:
                    swaps.append({"variant": variant, "alias": alias, "pair": name, "status": "OK", "metric": metric,
                                  **swap[metric]})
        for name, entry in (p1.get("uv") or {}).items():
            uv.append({"variant": variant, "pair": name, **entry})
    denominators = {"images_per_variant": 2 * len(PRIMARY), "primary_seeds_per_case": len(PRIMARY),
                    "swap_images_per_table": 2, "note": ("A2 needs 3/3 primary pairs of the same arm on each case; the "
                                                         "swap counts are per table of two images")}
    problems = list((a65_run or {}).get("problems") or [])
    return {"status": (a65_run or {}).get("status", "MISSING"), "images": images, "swaps": swaps, "uv": uv,
            "denominators": denominators, "problems": problems}
