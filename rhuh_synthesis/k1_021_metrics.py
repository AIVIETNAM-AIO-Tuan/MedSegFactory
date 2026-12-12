"""EXP-2026-021 (card ``experiments/registry/EXP-2026-021.md``, A2): readings, guards, the three-state labels, the
baseline-drift check against EXP-2026-020 and the selection, CPU only.

Every reading of 020 (``k1_joint_refine_metrics.score_output``) is kept as is; 021 adds the full 4 x 4 confusion
matrix (patch and complete pieces), the piece and shell levels, the absolute cavity gate on the final J images and
the J0 guard of J1/J2. Thresholds are the card's engineering choices locked in ``configs/experiments/EXP-2026-021.json``
before the run, not clinical thresholds. Two TRAIN patches with an oracle scaffold: capacity only, no population
statistics, no generalization. Nothing here names a patient.

Order of a variant's label (card "Thứ tự xử lý", six primary outputs: noise = base seed in 11/22/33):
BLOCKED (failed, missing or non-finite output, or a missing control) -> INCONCLUSIVE (a final image whose cavity ROI
or rim is under the floor: a missing measurement reference) -> REJECT (a guard broken: base, J0 rule, absolute cavity,
relative cavity on an evaluable base) -> JOINT_CAPACITY_ONLY (label part and image part) / LABEL_ONLY / IMAGE_ONLY /
FAIL. R variants are labelled by the same rule with the base guard only (their image is the base; the cavity guard
is not scored for R, C21-07) and are never selected. A run-level BLOCKED (a technical failure, a missing control or
BASELINE_DRIFT) replaces every label; the labels the rule gives without it stay in the record as
``classification`` for the researcher, never as the decision.
"""
from __future__ import annotations

import numpy as np

from . import k1_joint_refine_metrics as KM

VARIANTS = ("R0", "J0", "R1", "J1", "J2")
J_VARIANTS = ("J0", "J1", "J2")
R_VARIANTS = ("R0", "R1")
R_OF = {"J0": "R0", "J1": "R1", "J2": "R1"}
PREVIOUS = {"J1": "J0", "J2": "J1"}
EXP020_ARM = {"R0": "read", "J0": "joint"}
DECISION_SEEDS = KM.DECISION_SEEDS
ALIASES = KM.ALIASES
LABELS = ("BLOCKED", "INCONCLUSIVE", "REJECT", "JOINT_CAPACITY_ONLY", "LABEL_ONLY", "IMAGE_ONLY", "FAIL")
MISSING_REFERENCE = "CAVITY_ROI_TOO_SMALL"


# ------------------------------------------------------------------------------------------------ readings ----

def confusion(labels, reference, region):
    """4 x 4 counts [reference ID][output ID] over ``region`` (IDs 0-3; the export has no reference ID 1)."""
    labels, reference = np.asarray(labels), np.asarray(reference)
    region = np.asarray(region, bool)
    out = np.zeros((4, 4), np.int64)
    ref, lab = reference[region].astype(np.int64), labels[region].astype(np.int64)
    if ((ref < 0) | (ref > 3) | (lab < 0) | (lab > 3)).any():
        raise ValueError("Labels must be IDs 0-3")
    np.add.at(out, (ref, lab), 1)
    return out.tolist()


def piece_confusion(labels, components, component_masks):
    """Per complete reference component: how its voxels are labelled in the output (counts of IDs 0-3)."""
    labels = np.asarray(labels)
    rows = []
    for meta, mask in zip(components, component_masks):
        if not meta["complete"]:
            continue
        values = labels[np.asarray(mask, bool)].astype(np.int64)
        rows.append({"component": meta["component"], "voxels": int(values.size),
                     "output_ids": np.bincount(values, minlength=4)[:4].tolist()})
    return rows


def piece_levels(image, post, components, component_masks, shells):
    """Per eligible component: the output's and POST's mean in the piece and in its fixed shell, and the MAE in the
    piece (card A2.2: report the piece and rim levels, to see a contrast made by darkening the rim)."""
    image, post = KM._image(image, "image"), KM._image(post, "post")
    rows = []
    for meta, mask, shell in zip(components, component_masks, shells):
        if not meta["eligible"]:
            continue
        mask, shell = np.asarray(mask, bool), np.asarray(shell, bool)
        rows.append({"component": meta["component"], "output_piece_mean": float(image[mask].mean()),
                     "output_shell_mean": float(image[shell].mean()), "post_piece_mean": float(post[mask].mean()),
                     "post_shell_mean": float(post[shell].mean()),
                     "mae_in_piece": float(np.abs(image[mask] - post[mask]).mean())})
    return rows


def absolute_cavity(reading, rule, rule021):
    """Card A2.5, new gate on the final J images: ROI and rim >= the floor, else MISSING_REFERENCE (``pass`` None);
    PASS iff L <= max_L and kappa >= min_kappa."""
    floor = int(rule["cavity_min_voxels"])
    if reading["cavity_voxels"] < floor or reading["rim_voxels"] < floor:
        return {"status": MISSING_REFERENCE, "pass": None, "L": reading["L"], "kappa": reading["kappa"]}
    passed = bool(reading["L"] <= float(rule021["absolute_cavity_max_L"])
                  and reading["kappa"] >= float(rule021["absolute_cavity_min_kappa"]))
    return {"status": "PASS" if passed else "FAIL", "pass": passed, "L": reading["L"], "kappa": reading["kappa"]}


def score_output021(*, variant, rule021, **kwargs):
    """One output's readings: 020's ``score_output`` (arm = the variant name) plus the 021 readings."""
    row = KM.score_output(arm=variant, **kwargs)
    if not row.get("finite"):
        return row
    labels, reference, valid = kwargs["labels"], kwargs["reference"], kwargs["valid"]
    row["confusion_patch"] = confusion(labels, reference, valid)
    row["confusion_pieces"] = piece_confusion(labels, kwargs["components"], kwargs["component_masks"])
    if kwargs["alias"] == "P1":
        row["piece_levels"] = piece_levels(kwargs["image"], kwargs["post"], kwargs["components"],
                                           kwargs["component_masks"], kwargs["shells"])
    if variant in J_VARIANTS:
        row["cavity_absolute"] = absolute_cavity(row["cavity"], kwargs["rule"], rule021)
    else:
        row["cavity_absolute"] = {"status": "NOT_SCORED_FOR_R", "pass": None}
    return row


# --------------------------------------------------------------------------------------------- variants ----

def cavity_preserved(values):
    """The handoff's report object for the relative cavity guard over the six primary outputs (``values``: True,
    False or None per output): value null when nothing is evaluable or a part is missing, false on any failure, true
    only when all six are evaluable and pass."""
    attempted = len(values)
    evaluable = sum(v is not None for v in values)
    passed = sum(v is True for v in values)
    if evaluable == 0:
        value, reason = None, "CAVITY_GUARD_UNEVALUATED"
    elif any(v is False for v in values):
        value, reason = False, "RELATIVE_GUARD_FAILED"
    elif evaluable < attempted:
        value, reason = None, "PARTLY_EVALUABLE"
    else:
        value, reason = True, "PASS"
    return {"metric": "cavity_preserved", "attempted": attempted, "technical_complete": attempted,
            "evaluable": evaluable, "passed": passed, "na": attempted - evaluable, "value": value, "reason": reason}


def variant_reading(rows, variant, rule021):
    """One variant's label from its six primary outputs (no run-level rule here). J1/J2 need J0's primary outputs
    (the J0 guard); without them the variant is BLOCKED (missing control)."""
    head = {"variant": variant, "role": "candidate" if variant in J_VARIANTS else "control"}
    keyed, problems, missing = KM._rows(rows, variant)
    if problems or missing:
        return {**head, "classification": "BLOCKED", "reason": f"failed or missing outputs {missing or problems}"}
    if not all(row["finite"] for row in keyed.values()):
        return {**head, "classification": "BLOCKED", "reason": "a non-finite output"}
    j0 = None
    if variant in PREVIOUS:
        j0, j0_problems, j0_missing = KM._rows(rows, "J0")
        if j0_problems or j0_missing or not all(row["finite"] for row in j0.values()):
            return {**head, "classification": "BLOCKED", "reason": "missing control: J0's primary outputs"}
    candidate = variant in J_VARIANTS
    guards = {}
    for (alias, seed), row in keyed.items():
        guard = {"base": row["base_guard"]["pass"], "j0": None, "cavity_absolute": None, "cavity_relative": None,
                 "cavity_status": None}
        if j0 is not None:
            bound = float(rule021["j0_mae_ratio_max"]) * j0[(alias, seed)]["base_guard"]["mae_to_post"]
            guard["j0"] = bool(row["base_guard"]["mae_to_post"] <= bound)
            guard["j0_bound"] = bound
        if candidate:
            guard["cavity_absolute"] = row["cavity_absolute"]["pass"]
            guard["cavity_absolute_status"] = row["cavity_absolute"]["status"]
            guard["cavity_relative"] = row["cavity_guard"]["pass"]
            guard["cavity_status"] = row["cavity_guard"]["status"]
        guards[f"{alias}|s{seed}"] = guard
    label_ok = [keyed[("P1", s)]["labels"]["pass"] for s in DECISION_SEEDS]
    negative_ok = [keyed[("N1", s)]["negative"]["pass"] for s in DECISION_SEEDS]
    image_ok = [keyed[("P1", s)]["image_at_components"]["pass"] for s in DECISION_SEEDS]
    parts = {"guards": guards, "positive_label_pass": label_ok, "negative_pass": negative_ok,
             "positive_image_pass": image_ok, "label_part": all(label_ok) and all(negative_ok),
             "image_part": all(image_ok)}
    if candidate:
        parts["cavity_preserved"] = cavity_preserved([g["cavity_relative"] for g in guards.values()])
    else:
        parts["cavity_preserved"] = {"metric": "cavity_preserved", "value": None, "reason": "NOT_SCORED_FOR_R"}
    missing_reference = sorted(k for k, g in guards.items() if candidate and g["cavity_absolute"] is None)
    broken = sorted(f"{k}:{name}" for k, g in guards.items() for name in ("base", "j0", "cavity_absolute",
                                                                         "cavity_relative") if g[name] is False)
    flags = []
    if candidate and parts["cavity_preserved"]["reason"] == "CAVITY_GUARD_UNEVALUATED":
        flags.append("CAVITY_GUARD_UNEVALUATED")
    if missing_reference:
        return {**head, **parts, "flags": flags, "classification": "INCONCLUSIVE",
                "reason": f"final-image cavity ROI or rim under the floor: {missing_reference}"}
    if broken:
        return {**head, **parts, "flags": flags, "classification": "REJECT", "reason": f"guards broken: {broken}"}
    if parts["label_part"] and parts["image_part"]:
        label = "JOINT_CAPACITY_ONLY"
    elif parts["label_part"]:
        label = "LABEL_ONLY"
    elif parts["image_part"]:
        label = "IMAGE_ONLY"
    else:
        label = "FAIL"
    if candidate and label == "JOINT_CAPACITY_ONLY" and parts["cavity_preserved"]["value"] is None:
        flags.append("RELATIVE_CAVITY_NA_NOT_PRESERVATION")
    return {**head, **parts, "flags": flags, "classification": label, "reason": None}


def worst_cases(rows, variant):
    """Descriptive: the P1 primary output with the lowest smallest-piece recall and the N1 one with the most ID 3."""
    keyed, problems, missing = KM._rows(rows, variant)
    if problems or missing or not all(row["finite"] for row in keyed.values()):
        return None
    p1 = []
    for seed in DECISION_SEEDS:
        pieces = [c for c in keyed[("P1", seed)]["labels"]["components"] if c["eligible"]]
        p1.append((min((c["recall"] for c in pieces), default=None), seed))
    n1 = [(keyed[("N1", s)]["negative"]["id3_voxels"], s) for s in DECISION_SEEDS]
    low = min((v for v in p1 if v[0] is not None), default=(None, None))
    high = max(n1)
    return {"P1_lowest_piece_recall": {"seed": low[1], "recall": low[0]},
            "N1_most_id3_voxels": {"seed": high[1], "id3_voxels": high[0]}}


def j_step_effects(rows, variant):
    """Descriptive J1-J0 and J2-J1 per primary seed (card A1: "J1−J0", "J2−J1"): label/image pass counts and, per
    eligible piece, the change in contrast ratio, piece mean, shell mean and MAE in the piece; ``rim_darkening`` marks
    a piece whose contrast moved toward POST's only through a darker shell while its piece MAE rose (A2.2 warning)."""
    if variant not in PREVIOUS:
        return None
    new, p1, m1 = KM._rows(rows, variant)
    old, p2, m2 = KM._rows(rows, PREVIOUS[variant])
    if p1 or m1 or p2 or m2:
        return None
    out = {"against": PREVIOUS[variant], "seeds": {}}
    for seed in DECISION_SEEDS:
        a, b = old[("P1", seed)], new[("P1", seed)]
        if not (a["finite"] and b["finite"]):
            continue
        before = {r["component"]: r for r in a.get("piece_levels", [])}
        ratio_a = {c["component"]: c for c in a["image_at_components"]["components"] if c["status"] != "NA"}
        ratio_b = {c["component"]: c for c in b["image_at_components"]["components"] if c["status"] != "NA"}
        pieces = []
        for level in b.get("piece_levels", []):
            c = level["component"]
            if c not in before or c not in ratio_a or c not in ratio_b:
                continue
            old_level = before[c]
            shell_change = level["output_shell_mean"] - old_level["output_shell_mean"]
            piece_change = level["output_piece_mean"] - old_level["output_piece_mean"]
            mae_change = level["mae_in_piece"] - old_level["mae_in_piece"]
            toward = abs(ratio_b[c]["magnitude_ratio"] - 1.0) < abs(ratio_a[c]["magnitude_ratio"] - 1.0)
            pieces.append({"component": c, "ratio_before": ratio_a[c]["magnitude_ratio"],
                           "ratio_after": ratio_b[c]["magnitude_ratio"], "piece_mean_change": piece_change,
                           "shell_mean_change": shell_change, "mae_in_piece_change": mae_change,
                           "rim_darkening": bool(toward and shell_change < 0 and piece_change <= 0 and mae_change > 0)})
        out["seeds"][int(seed)] = {"label_pass": [a["labels"]["pass"], b["labels"]["pass"]],
                                   "image_pass": [a["image_at_components"]["pass"], b["image_at_components"]["pass"]],
                                   "pieces": pieces}
    out["rim_darkening_any"] = any(p["rim_darkening"] for s in out["seeds"].values() for p in s["pieces"])
    return out


# ------------------------------------------------------------------------------------------ drift vs 020 ----

def _distance(name, old, new, threshold, *, at_least=True):
    """A reading of 020 and 021 with its threshold and signed distances (positive = on the passing side)."""
    def side(value):
        if value is None:
            return None
        return float(value) - float(threshold) if at_least else float(threshold) - float(value)

    return {"reading": name, "exp020": old, "exp021": new, "threshold": threshold,
            "exp020_margin": side(old), "exp021_margin": side(new)}


def baseline_drift(rows, rows020, rule, *, cache_reused, tolerance=1e-9):
    """Card A0.5 with C21-02 "Khi triển khai": R0 against 020's D-read and J0 against 020's D-joint on the six primary
    outputs. A flip of N1's pass, of P1's label or image pass, of an eligible piece's label pass or of its contrast sign
    is BASELINE_DRIFT; every compared reading is listed with its distance to the threshold. With 020's base cache
    reused, R0's image is the same base array as D-read's, so its image readings must equal 020's (within
    ``tolerance``); a difference is drift too."""
    if rows020 is None:
        return {"status": "NOT_COMPARABLE", "reason": "the EXP-2026-020 scores are missing", "flips": [],
                "readings": []}
    flips, readings, exact = [], [], []
    for variant, arm in EXP020_ARM.items():
        new, p1, m1 = KM._rows(rows, variant)
        old, p2, m2 = KM._rows(rows020, arm)
        if p1 or m1 or p2 or m2:
            return {"status": "NOT_COMPARABLE", "reason": f"{variant} or 020 {arm}: missing primary outputs",
                    "flips": [], "readings": []}
        for seed in DECISION_SEEDS:
            tag = f"{variant} vs 020 {arm} s{seed}"
            a, b = old[("N1", seed)]["negative"], new[("N1", seed)]["negative"]
            readings.append({"compare": tag, **_distance("N1 ID 3 voxels", a["id3_voxels"], b["id3_voxels"],
                                                         rule["negative_id3_voxels_max"], at_least=False)})
            if a["pass"] != b["pass"]:
                flips.append(f"{tag}: N1 pass {a['pass']} -> {b['pass']}")
            a, b = old[("P1", seed)], new[("P1", seed)]
            readings.append({"compare": tag, **_distance("P1 ID 3 Dice", a["labels"]["id3_dice"],
                                                         b["labels"]["id3_dice"], rule["id3_dice_min"])})
            for part in ("labels", "image_at_components"):
                if a[part]["pass"] != b[part]["pass"]:
                    flips.append(f"{tag}: P1 {part} pass {a[part]['pass']} -> {b[part]['pass']}")
            old_pieces = {c["component"]: c for c in a["labels"]["components"] if c["eligible"]}
            new_pieces = {c["component"]: c for c in b["labels"]["components"] if c["eligible"]}
            old_image = {c["component"]: c for c in a["image_at_components"]["components"] if c["status"] != "NA"}
            new_image = {c["component"]: c for c in b["image_at_components"]["components"] if c["status"] != "NA"}
            if set(old_pieces) != set(new_pieces) or set(old_image) != set(new_image):
                flips.append(f"{tag}: the eligible pieces differ")
                continue
            for c in sorted(old_pieces):
                x, y = old_pieces[c], new_pieces[c]
                readings.append({"compare": tag, "component": c,
                                 **_distance("piece recall", x["recall"], y["recall"], rule["component_recall_min"])})
                readings.append({"compare": tag, "component": c,
                                 **_distance("piece Dice", x["component_dice"], y["component_dice"],
                                             rule["component_dice_min"])})
                if x["pass"] != y["pass"]:
                    flips.append(f"{tag}: piece {c} label pass {x['pass']} -> {y['pass']}")
            for c in sorted(old_image):
                x, y = old_image[c], new_image[c]
                readings.append({"compare": tag, "component": c,
                                 **_distance("contrast ratio (min side)", x["magnitude_ratio"], y["magnitude_ratio"],
                                             rule["contrast_ratio_min"])})
                readings.append({"compare": tag, "component": c,
                                 **_distance("contrast ratio (max side)", x["magnitude_ratio"], y["magnitude_ratio"],
                                             rule["contrast_ratio_max"], at_least=False)})
                readings.append({"compare": tag, "component": c, "reading": "output contrast",
                                 "exp020": x["output_contrast"], "exp021": y["output_contrast"]})
                if x["same_sign"] != y["same_sign"]:
                    flips.append(f"{tag}: piece {c} contrast sign agrees with POST {x['same_sign']} -> "
                                 f"{y['same_sign']}")
                if cache_reused and variant == "R0":
                    for key in ("output_contrast", "magnitude_ratio", "mae_in_component"):
                        if abs(float(x[key]) - float(y[key])) > tolerance:
                            exact.append(f"{tag}: piece {c} {key} {x[key]} vs {y[key]}")
            if cache_reused and variant == "R0":
                x, y = a["base_guard"]["mae_to_post"], b["base_guard"]["mae_to_post"]
                if abs(float(x) - float(y)) > tolerance:
                    exact.append(f"{tag}: MAE to POST {x} vs {y}")
    status = "BASELINE_DRIFT" if flips or exact else "NO_DRIFT"
    return {"status": status, "flips": flips, "r0_image_not_exact": exact, "readings": readings,
            "cache_reused": bool(cache_reused),
            "rule": "card A0.5 + C21-02 'Khi triển khai': any flip, or (cache reused) an R0 image reading that differs "
                    "from 020's D-read, is BASELINE_DRIFT and blocks the decision; the readings list the distances"}


# ------------------------------------------------------------------------------------------------- run ----

def run_reading(rows, rows020, rule, rule021, *, blocked=None, inconclusive=None, cache_reused=None, flags=()):
    """Every variant's label, the drift check, the comparisons with R and the selection J0 -> J1 -> J2."""
    scope = ("two TRAIN cases, oracle scaffold and oracle support S: capacity only; no PROMOTE, no generalization, "
             "no population CI; synthetic images and labels, not ground truth")
    if blocked or inconclusive:
        label = "BLOCKED" if blocked else "INCONCLUSIVE"
        return {"decision": label, "reason": blocked or inconclusive, "variants": {
            v: {"variant": v, "decision": label, "classification": None} for v in VARIANTS},
            "drift": None, "selection": None, "next": "STOP", "flags": sorted(set(flags)), "scope": scope}
    readings = {v: variant_reading(rows, v, rule021) for v in VARIANTS}
    technical = [f"{v}: {r['reason']}" for v, r in readings.items() if r["classification"] == "BLOCKED"]
    drift = baseline_drift(rows, rows020, rule, cache_reused=bool(cache_reused))
    reasons = list(technical)
    if drift["status"] == "NOT_COMPARABLE":
        reasons.append(f"missing control: {drift['reason']}")
    elif drift["status"] == "BASELINE_DRIFT":
        reasons.append("BASELINE_DRIFT (unexplained): " + "; ".join((drift["flips"] + drift["r0_image_not_exact"])[:12]))
    blocked = "; ".join(reasons) if reasons else None
    variants = {}
    for v, reading in readings.items():
        variants[v] = {**reading, "decision": "BLOCKED" if blocked else reading["classification"],
                       "worst_cases": worst_cases(rows, v)}
    comparisons = {}
    for v in J_VARIANTS:
        r = readings[R_OF[v]]
        sufficient = bool(r.get("label_part"))
        comparisons[v] = {"against": R_OF[v], "r_classification": r["classification"],
                          "r_label_part": r.get("label_part"), "j_classification": readings[v]["classification"],
                          "note": ("R already passes the label part: a J label pass is not a co-generation benefit"
                                   if sufficient else None),
                          "step_effects": j_step_effects(rows, v)}
    selection = None
    if not blocked:
        selection = next((v for v in J_VARIANTS if variants[v]["decision"] == "JOINT_CAPACITY_ONLY"), None)
    notes = []
    if selection == "J2":
        j1_better = _better(readings["J1"], readings["J0"])
        notes.append("J2 is not evidence for CEbal: J1 did not improve on J0" if not j1_better else
                     "J1 improved on J0 in label or image passes")
    if blocked:
        step = "STOP: BLOCKED, check the cause before any reading"
    elif selection is None:
        step = "STOP_B_TO_D: no J variant passed; hand over the traces and the worst cases"
    elif variants[selection]["cavity_preserved"]["value"] is None:
        step = f"{selection}: B may only add a valid-base cavity check before any prior (relative cavity guard NA)"
    else:
        step = f"{selection}: the recipe may move to B"
    return {"decision": "BLOCKED" if blocked else ("SELECTED" if selection else "NO_VARIANT_PASSED"),
            "reason": blocked, "variants": variants, "drift": drift, "comparisons": comparisons,
            "selection": selection, "next": step, "notes": notes,
            "flags": sorted(set(flags) | {f for v in J_VARIANTS for f in readings[v].get("flags", [])}),
            "scope": scope}


def _better(new, old):
    """True when ``new`` passes more P1 label, N1 or P1 image checks than ``old`` (descriptive)."""
    def score(reading):
        return sum(bool(v) for key in ("positive_label_pass", "negative_pass", "positive_image_pass")
                   for v in reading.get(key, []))

    return score(new) > score(old)


# ----------------------------------------------------------------------------------------------- traces ----

def trace_readings(trace, base, alpha, post, components, component_masks, shells, *, alias):
    """Descriptive readings of a traced trajectory (computed after the outputs are locked): per traced step its real
    timestep, then per eligible piece the contrast of X_t = B + alpha r0_t against the fixed shell, the piece MAE to
    POST, the shell mean, the mean ID 3 probability and its margins over ID 0 and ID 2 in the piece. A case without an
    eligible piece (N1) gives null with NO_REFERENCE_COMPONENT."""
    base, post, alpha = KM._image(base, "base"), KM._image(post, "post"), np.asarray(alpha, np.float64)
    steps = np.asarray(trace["trace_steps"]).tolist()
    timesteps = np.asarray(trace["trace_timesteps"]).tolist()
    residual, probs = np.asarray(trace["trace_residual"], np.float64), np.asarray(trace["trace_mask_probs"], np.float64)
    eligible = [(meta, np.asarray(m, bool), np.asarray(s, bool)) for meta, m, s in zip(components, component_masks, shells)
                if meta["eligible"]]
    out = []
    for i, (step, timestep) in enumerate(zip(steps, timesteps)):
        if not eligible:
            out.append({"step": int(step), "timestep": int(timestep), "pieces": None,
                        "status": "NO_REFERENCE_COMPONENT", "alias": alias})
            continue
        image = base + alpha * residual[i]
        pieces = []
        for meta, mask, shell in eligible:
            p3, p0, p2 = probs[i][3][mask], probs[i][0][mask], probs[i][2][mask]
            pieces.append({"component": meta["component"],
                           "contrast": float(image[mask].mean() - image[shell].mean()),
                           "post_contrast": float(post[mask].mean() - post[shell].mean()),
                           "mae_in_piece": float(np.abs(image[mask] - post[mask]).mean()),
                           "shell_mean": float(image[shell].mean()), "id3_probability": float(p3.mean()),
                           "id3_minus_id0": float((p3 - p0).mean()), "id3_minus_id2": float((p3 - p2).mean())})
        out.append({"step": int(step), "timestep": int(timestep), "pieces": pieces, "status": "OK", "alias": alias})
    return out
