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

from . import k1_021_revisions as RV
from . import k1_joint_refine_metrics as KM
from .skeleton_test import f_scale

_R1 = RV.revision_spec(RV.VERSION_R1)  # every function below defaults to r1's roles (r1's readings stay identical)
VARIANTS = _R1["order"]
J_VARIANTS = _R1["candidates"]
R_VARIANTS = _R1["controls"]
R_OF = _R1["comparators"]
PREVIOUS = _R1["previous"]
EXP020_ARM = {"R0": "read", "J0": "joint"}
RECOVERY = ("SUPPORTED", "J2_PASSED_IN_THIS_RUN", "J2_DID_NOT_FAIL_ON_THE_CAVITY", "J3_DID_NOT_RECOVER_THE_CAVITY",
            "J3_FAILED_A2", "NOT_EVALUATED")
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


def _roles(roles):
    """A revision table (``k1_021_revisions.revision_spec``) or r1's when None."""
    return _R1 if roles is None else roles


def score_output021(*, variant, rule021, roles=None, **kwargs):
    """One output's readings: 020's ``score_output`` (arm = the variant name) plus the 021 readings; the absolute
    cavity gate is scored on the revision's candidates (r2: J3 too)."""
    row = KM.score_output(arm=variant, **kwargs)
    if not row.get("finite"):
        return row
    labels, reference, valid = kwargs["labels"], kwargs["reference"], kwargs["valid"]
    row["confusion_patch"] = confusion(labels, reference, valid)
    row["confusion_pieces"] = piece_confusion(labels, kwargs["components"], kwargs["component_masks"])
    if kwargs["alias"] == "P1":
        row["piece_levels"] = piece_levels(kwargs["image"], kwargs["post"], kwargs["components"],
                                           kwargs["component_masks"], kwargs["shells"])
    if variant in _roles(roles)["candidates"]:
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


def variant_reading(rows, variant, rule021, roles=None):
    """One variant's label from its six primary outputs (no run-level rule here). J1/J2 (r2: and J3) need J0's
    primary outputs (the J0 guard); without them the variant is BLOCKED (missing control)."""
    roles = _roles(roles)
    head = {"variant": variant, "role": "candidate" if variant in roles["candidates"] else "control"}
    keyed, problems, missing = KM._rows(rows, variant)
    if problems or missing:
        return {**head, "classification": "BLOCKED", "reason": f"failed or missing outputs {missing or problems}"}
    if not all(row["finite"] for row in keyed.values()):
        return {**head, "classification": "BLOCKED", "reason": "a non-finite output"}
    j0 = None
    if variant in roles["previous"]:
        j0, j0_problems, j0_missing = KM._rows(rows, "J0")
        if j0_problems or j0_missing or not all(row["finite"] for row in j0.values()):
            return {**head, "classification": "BLOCKED", "reason": "missing control: J0's primary outputs"}
    candidate = variant in roles["candidates"]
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


def j_step_effects(rows, variant, against=None, roles=None):
    """Descriptive J1-J0 and J2-J1 (r2: J3-J2, and J3-J1 with ``against``) per primary seed (card A1: "J1−J0",
    "J2−J1"): label/image pass counts and, per eligible piece, the change in contrast ratio, piece mean, shell mean and
    MAE in the piece; ``rim_darkening`` marks a piece whose contrast moved toward POST's only through a darker shell
    while its piece MAE rose (A2.2 warning; its absence is not evidence that the shell did not change)."""
    against = _roles(roles)["previous"].get(variant) if against is None else against
    if against is None:
        return None
    new, p1, m1 = KM._rows(rows, variant)
    old, p2, m2 = KM._rows(rows, against)
    if p1 or m1 or p2 or m2:
        return None
    out = {"against": against, "seeds": {}}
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

def run_reading(rows, rows020, rule, rule021, *, blocked=None, inconclusive=None, cache_reused=None, flags=(),
                roles=None):
    """Every variant's label, the drift check, the comparisons with R and the selection J0 -> J1 -> J2 (r2: -> J3,
    and the recovery reading of card A5.3). r1's reading is unchanged (no r2 key is added for r1). What a table adds
    is read from its features (``RV.features``): any feature adds the revision's name, "recovery" the A5.3 reading."""
    roles = _roles(roles)
    order, candidates, features = roles["order"], roles["candidates"], RV.features(roles)
    scope = ("two TRAIN cases, oracle scaffold and oracle support S: capacity only; no PROMOTE, no generalization, "
             "no population CI; synthetic images and labels, not ground truth")
    if blocked or inconclusive:
        label = "BLOCKED" if blocked else "INCONCLUSIVE"
        out = {"decision": label, "reason": blocked or inconclusive, "variants": {
            v: {"variant": v, "decision": label, "classification": None} for v in order},
            "drift": None, "selection": None, "next": "STOP", "flags": sorted(set(flags)), "scope": scope}
        if features:
            out["revision"] = roles["revision"]
        if "recovery" in features:
            out["recovery"] = {"status": "NOT_EVALUATED", "classification": None,
                               "reason": f"the run is {label} before any variant reading"}
        return out
    readings = {v: variant_reading(rows, v, rule021, roles) for v in order}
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
    for v in candidates:
        r = readings[roles["comparators"][v]]
        sufficient = bool(r.get("label_part"))
        comparisons[v] = {"against": roles["comparators"][v], "r_classification": r["classification"],
                          "r_label_part": r.get("label_part"), "j_classification": readings[v]["classification"],
                          "note": ("R already passes the label part: a J label pass is not a co-generation benefit"
                                   if sufficient else None),
                          "step_effects": j_step_effects(rows, v, roles=roles)}
        if v in roles["also_against"]:
            other = roles["also_against"][v]
            comparisons[v]["also_against"] = {"variant": other, "classification": readings[other]["classification"],
                                              "step_effects": j_step_effects(rows, v, against=other, roles=roles)}
    selection = None
    if not blocked:
        selection = next((v for v in candidates if variants[v]["decision"] == "JOINT_CAPACITY_ONLY"), None)
    notes = []
    if selection in ("J2", "J3"):
        j1_better = _better(readings["J1"], readings["J0"])
        notes.append(f"{selection} is not evidence for CEbal: J1 did not improve on J0" if not j1_better else
                     "J1 improved on J0 in label or image passes")
    if selection == "J3":
        notes.append("J3 selected: J2 did not pass in this run (card A5.3: no credit to J3 when J2 passes; see "
                     "recovery for whether J2 failed on the cavity)")
    if blocked:
        step = "STOP: BLOCKED, check the cause before any reading"
    elif selection is None:
        step = "STOP_B_TO_D: no J variant passed; hand over the traces and the worst cases"
    elif variants[selection]["cavity_preserved"]["value"] is None:
        step = f"{selection}: B may only add a valid-base cavity check before any prior (relative cavity guard NA)"
    else:
        step = f"{selection}: the recipe may move to B"
    out = {"decision": "BLOCKED" if blocked else ("SELECTED" if selection else "NO_VARIANT_PASSED"),
           "reason": blocked, "variants": variants, "drift": drift, "comparisons": comparisons,
           "selection": selection, "next": step, "notes": notes,
           "flags": sorted(set(flags) | {f for v in candidates for f in readings[v].get("flags", [])}),
           "scope": scope}
    if features:
        out["revision"] = roles["revision"]
    if "recovery" in features:
        recovery = recovery_reading(readings)
        out["recovery"] = {**recovery, "classification": recovery["status"]}
        if blocked:
            out["recovery"].update(status="NOT_EVALUATED", reason=f"the run is BLOCKED ({blocked[:200]}); the "
                                                                 "classification keeps what the rule gives without it")
    return out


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


# ------------------------------------------------------------------------------------- r2 (card A5.3) ----

def _cavity_failed(guard):
    return guard.get("cavity_absolute") is False or guard.get("cavity_relative") is False


def recovery_reading(readings):
    """Card A5.3, the recovery hypothesis: SUPPORTED only when J2 of the same run fails the cavity (an absolute or
    relative cavity guard is False on a primary image), J3 passes the absolute cavity gate (and no relative guard
    fails) on every one of those images, and J3 passes all of A2 (JOINT_CAPACITY_ONLY). Otherwise the first reason
    that applies: J2_PASSED_IN_THIS_RUN (no credit to J3), J2_DID_NOT_FAIL_ON_THE_CAVITY, J3_DID_NOT_RECOVER_THE_CAVITY,
    J3_FAILED_A2 (e.g. the image signal is lost), NOT_EVALUATED. Descriptive of one training seed on two TRAIN
    patches; it never changes the selection."""
    j2, j3 = readings.get("J2") or {}, readings.get("J3") or {}
    head = {"j2_classification": j2.get("classification"), "j3_classification": j3.get("classification"),
            "rule": ("card A5.3: J2 (same run) fails the cavity, J3 recovers it on those images and passes all of A2; "
                     "one training seed, two TRAIN patches, capacity only")}
    if (j2.get("classification") in (None, "BLOCKED", "INCONCLUSIVE")
            or j3.get("classification") in (None, "BLOCKED", "INCONCLUSIVE")):
        return {**head, "status": "NOT_EVALUATED", "reason": "J2 or J3 has no complete reading",
                "j2_cavity_failures": [], "j3_at_those_images": {}}
    failing = sorted(key for key, guard in (j2.get("guards") or {}).items() if _cavity_failed(guard))
    guards3 = j3.get("guards") or {}
    at = {key: {"cavity_absolute": guards3.get(key, {}).get("cavity_absolute"),
                "cavity_relative": guards3.get(key, {}).get("cavity_relative")} for key in failing}
    recovered = bool(failing) and all(v["cavity_absolute"] is True and v["cavity_relative"] is not False
                                      for v in at.values())
    if j2["classification"] == "JOINT_CAPACITY_ONLY":
        status, reason = "J2_PASSED_IN_THIS_RUN", "J2 passed in this run: the simplest passing arm is selected"
    elif not failing:
        status, reason = "J2_DID_NOT_FAIL_ON_THE_CAVITY", f"J2 is {j2['classification']} without a cavity failure"
    elif not recovered:
        status, reason = "J3_DID_NOT_RECOVER_THE_CAVITY", "J3 fails the cavity on an image where J2 failed it"
    elif j3["classification"] != "JOINT_CAPACITY_ONLY":
        status, reason = "J3_FAILED_A2", f"J3 recovers the cavity there but is {j3['classification']}: " + str(
            j3.get("reason") or "a label or image gate failed")
    else:
        status, reason = "SUPPORTED", ("J2 failed the cavity, J3 recovered it on those images and passed all of A2: "
                                       "removing the direct gradient through the rET shell changed the cavity "
                                       "outcome in this run")
    return {**head, "status": status, "reason": reason, "j2_cavity_failures": failing, "j3_at_those_images": at}


def _margin(value, threshold, *, at_least):
    if value is None:
        return None
    return float(value) - float(threshold) if at_least else float(threshold) - float(value)


def image_failures(row, guard, rule, rule021):
    """Why one primary image fails, in words (presentation only; the decision is ``variant_reading``'s)."""
    if not row.get("finite"):
        return ["non-finite output"]
    out, base = [], row["base_guard"]
    if not base["outside_F_exact"]:
        out.append(f"changed outside F (max {base['outside_F_max_abs']:.3g})")
    if base["mae_to_post"] is not None and base["mae_to_post"] > base["mae_bound"]:
        out.append(f"MAE {base['mae_to_post']:.4f} > 1.05 x B ({base['mae_bound']:.4f})")
    if guard.get("j0") is False:
        out.append(f"MAE {base['mae_to_post']:.4f} > 1.05 x J0 ({guard['j0_bound']:.4f})")
    absolute = row.get("cavity_absolute") or {}
    if absolute.get("status") == "FAIL":
        if absolute["L"] > float(rule021["absolute_cavity_max_L"]):
            out.append(f"L {absolute['L']:.4f} > {float(rule021['absolute_cavity_max_L']):.2f}")
        if absolute["kappa"] < float(rule021["absolute_cavity_min_kappa"]):
            out.append(f"kappa {absolute['kappa']:.4f} < {float(rule021['absolute_cavity_min_kappa']):.2f}")
    elif absolute.get("status") == MISSING_REFERENCE:
        out.append("cavity ROI or rim under the floor (missing reference)")
    if row["cavity_guard"]["pass"] is False:
        out.append("relative cavity guard failed")
    if row["alias"] == "P1":
        labels = row["labels"]
        if labels["id3_dice"] is None or labels["id3_dice"] < float(rule["id3_dice_min"]):
            out.append(f"P1 ID3 Dice {_short(labels['id3_dice'])} < {float(rule['id3_dice_min']):.2f}")
        for c in labels["components"]:
            if c["eligible"] and not c["pass"]:
                out.append(f"piece {c['component']}: recall {c['recall']:.3f}, Dice {c['component_dice']:.3f}")
        for c in row["image_at_components"]["components"]:
            if c["status"] == "FAIL":
                out.append(f"piece {c['component']}: contrast {c['output_contrast']:+.4f} vs POST "
                           f"{c['post_contrast']:+.4f} (x{c['magnitude_ratio']:.3f}, same sign {c['same_sign']})")
    elif not row["negative"]["pass"]:
        out.append(f"N1 ID3 voxels {row['negative']['id3_voxels']} > {int(rule['negative_id3_voxels_max'])}")
    return out


def _short(value):
    return "None" if value is None else f"{float(value):.3f}"


def decision_table(rows, decision, rule, rule021, roles=None):
    """One line per variant and primary image (the notebook's table, card A5.3): decision and label, L, kappa and
    their distances to the absolute gate (positive = passing side), the cavity statuses, MAE ratios and the reasons
    the image fails. Presentation of the stored readings only."""
    roles = _roles(roles)
    lines = []
    for variant in roles["order"]:
        reading = (decision.get("variants") or {}).get(variant) or {}
        keyed, _, _ = KM._rows(rows, variant)
        for alias in ALIASES:
            for seed in DECISION_SEEDS:
                row, guard = keyed.get((alias, seed)), (reading.get("guards") or {}).get(f"{alias}|s{seed}", {})
                head = {"variant": variant, "role": reading.get("role"), "decision": reading.get("decision"),
                        "classification": reading.get("classification"), "alias": alias, "seed": seed}
                if row is None or not row.get("finite"):
                    lines.append({**head, "failures": ["missing or non-finite output"]})
                    continue
                cavity, base = row["cavity"], row["base_guard"]
                j0_bound = guard.get("j0_bound")
                lines.append({
                    **head, "L": cavity["L"], "rim_mean_f": cavity["rim_mean_f"], "kappa": cavity["kappa"],
                    "L_margin": _margin(cavity["L"], rule021["absolute_cavity_max_L"], at_least=False),
                    "kappa_margin": _margin(cavity["kappa"], rule021["absolute_cavity_min_kappa"], at_least=True),
                    "cavity_absolute": (row.get("cavity_absolute") or {}).get("status"),
                    "cavity_relative": row["cavity_guard"]["status"],
                    "mae_over_base": None if not base["base_mae_to_post"] else base["mae_to_post"] / base[
                        "base_mae_to_post"],
                    "mae_over_j0": None if not j0_bound else base["mae_to_post"] / (
                        j0_bound / float(rule021["j0_mae_ratio_max"])),
                    "p1_id3_dice": row["labels"]["id3_dice"] if alias == "P1" else None,
                    "p1_label_pass": row["labels"]["pass"] if alias == "P1" else None,
                    "p1_image_pass": row["image_at_components"]["pass"] if alias == "P1" else None,
                    "n1_id3_voxels": row["negative"]["id3_voxels"] if alias == "N1" else None,
                    "failures": image_failures(row, guard, rule, rule021)})
    return lines


def _f(image, level):
    return np.asarray(f_scale(KM._image(image, "image"), level), np.float64)


def rim_decomposition(new, old, rim, shells, level):
    """Card A5.3: the change of the cavity rim's mean f from ``old`` to ``new`` split into the part on the rim's
    intersection with the loss's rET shells and the rest, each the summed change on that part divided by the whole
    rim's size; their sum must equal the change of the rim mean (checked here)."""
    rim = np.asarray(rim, bool)
    union = np.zeros(rim.shape, bool)
    for shell in shells:
        union |= np.asarray(shell, bool)
    if not rim.any():
        return {"rim_voxels": 0, "status": "NO_RIM"}
    delta = _f(new, level) - _f(old, level)
    inter, rest = rim & union, rim & ~union
    total = float(delta[rim].mean())
    part_i, part_r = float(delta[inter].sum()) / int(rim.sum()), float(delta[rest].sum()) / int(rim.sum())
    return {"status": "OK", "rim_voxels": int(rim.sum()), "intersection_voxels": int(inter.sum()),
            "rest_voxels": int(rest.sum()), "delta_rim_mean_f": total, "intersection_contribution_f": part_i,
            "rest_contribution_f": part_r, "sum_check_abs_error": abs(part_i + part_r - total)}


def change_outside_pieces(new, old, valid, edit, pieces, shells, level):
    """Card A5.3: the mean change from ``old`` to ``new`` on valid ∩ F outside every reference piece and every loss
    shell (f scale and image scale), with the region's size."""
    region = np.asarray(valid, bool) & np.asarray(edit, bool)
    for mask in (*pieces, *shells):
        region &= ~np.asarray(mask, bool)
    if not region.any():
        return {"voxels": 0, "delta_mean_f": None, "delta_mean_image": None}
    new_i, old_i = KM._image(new, "new"), KM._image(old, "old")
    return {"voxels": int(region.sum()), "delta_mean_f": float((_f(new, level) - _f(old, level))[region].mean()),
            "delta_mean_image": float((new_i.astype(np.float64) - old_i)[region].mean())}


def piece_table(row):
    """Card A5.3: per eligible reference piece of a P1 output, TP, the matched generated size, precision (None when
    nothing is matched), Dice, recall, extra voxels, the MAE in the piece, the piece and shell levels and the signed
    contrast with POST's."""
    levels = {r["component"]: r for r in row.get("piece_levels", [])}
    image = {c["component"]: c for c in row["image_at_components"]["components"] if c["status"] != "NA"}
    out = []
    for c in row["labels"]["components"]:
        if not c["eligible"]:
            continue
        level, contrast = levels.get(c["component"], {}), image.get(c["component"], {})
        matched = int(c["generated_voxels"])
        out.append({"component": c["component"], "tp": int(c["overlap"]), "matched_size": matched,
                    "precision": None if matched == 0 else int(c["overlap"]) / matched,
                    "dice": c["component_dice"], "recall": c["recall"], "extra_voxels": matched - int(c["overlap"]),
                    "mae_in_piece": level.get("mae_in_piece"), "piece_mean": level.get("output_piece_mean"),
                    "shell_mean": level.get("output_shell_mean"), "post_piece_mean": level.get("post_piece_mean"),
                    "post_shell_mean": level.get("post_shell_mean"),
                    "contrast": contrast.get("output_contrast"), "post_contrast": contrast.get("post_contrast"),
                    "ratio": contrast.get("magnitude_ratio"), "same_sign": contrast.get("same_sign")})
    return out


def z_errors(image, post, valid, edit):
    """Card A5.3 "sai số theo z": per axial slice, the MAE to POST on valid ∩ F (None for a slice without voxels)."""
    image, post = KM._image(image, "image"), KM._image(post, "post")
    region = np.asarray(valid, bool) & np.asarray(edit, bool)
    return [float(np.abs(image[z] - post[z])[region[z]].mean()) if region[z].any() else None
            for z in range(image.shape[0])]


DIAGNOSTIC_VARIANTS = RV.LEGACY_DIAGNOSTICS["r2"]["variants"]  # r2's; a run reads its own (``RV.diagnostics_of``)
DIAGNOSTIC_PAIRS = RV.LEGACY_DIAGNOSTICS["r2"]["pairs"]


def r2_diagnostics(rows, images, cases, rule021, roles=None):
    """Card A5.3 "Chẩn đoán, không thêm ngưỡng", J1/J2/J3 by case and primary seed, from the saved arrays (another
    role table names its own variants and pairs, ``RV.diagnostics_of``: r3 adds J4, EXP-2026-025 has J1/J2/S2/X2;
    r2's table is the default and reads as before):

    - the cavity table: L, rim mean, kappa, their distances to the absolute gate, and the changes J3-J2, J3-J1;
    - the rim decomposition (intersection with the loss's rET shells vs the rest) and the mean change on valid ∩ F
      outside the pieces and the shells, for J3-J2, J3-J1 and J2-J1;
    - per piece (P1): TP, matched size, precision, Dice, recall, extra voxels, MAE, levels, signed contrast;
    - FP (P1 ID3 outside the reference, N1 ID3), Dice ID2, Dice ID1 with the weak W, the error by z and the
      out-of-range share.

    ``images[(variant, alias, seed)]`` are the output images; ``cases[alias]`` holds ``post``, ``valid``, ``edit``,
    ``rim``, ``level``, ``pieces`` (every reference component mask) and ``shells`` (the loss's H shells). No new
    threshold: the distances use the card's gates only."""
    plan = RV.diagnostics_of(RV.revision_spec(RV.VERSION_R2) if roles is None else roles)
    variants, image_pairs, cavity_pairs = plan["variants"], plan["pairs"], plan["cavity_pairs"]
    keyed = {v: KM._rows(rows, v)[0] for v in variants}
    table, pairs, pieces, others = [], [], [], []
    for alias in ALIASES:
        case = cases[alias]
        for seed in DECISION_SEEDS:
            entry = {"alias": alias, "seed": seed}
            for v in variants:
                row = keyed[v].get((alias, seed))
                if row is None or not row.get("finite"):
                    entry[v] = None
                    continue
                cav = row["cavity"]
                entry[v] = {"L": cav["L"], "rim_mean_f": cav["rim_mean_f"], "kappa": cav["kappa"],
                            "L_margin": _margin(cav["L"], rule021["absolute_cavity_max_L"], at_least=False),
                            "kappa_margin": _margin(cav["kappa"], rule021["absolute_cavity_min_kappa"],
                                                    at_least=True)}
                if alias == "P1":
                    pieces.append({"variant": v, "alias": alias, "seed": seed, "pieces": piece_table(row)})
                fp = row["labels"]["id3_fp_voxels"] if alias == "P1" else row["negative"]["id3_voxels"]
                image = images.get((v, alias, seed))
                others.append({"variant": v, "alias": alias, "seed": seed, "id3_false_positive_voxels": fp,
                               "id2_dice_expert": row["classes"]["id2_dice_expert"],
                               "id1_dice_weak_cavity_rule_derived": row["classes"][
                                   "id1_dice_weak_cavity_rule_derived"],
                               "out_of_unit_range_fraction": row["base_guard"]["out_of_unit_range_fraction"],
                               "z_mae_in_F": None if image is None else z_errors(image, case["post"], case["valid"],
                                                                                 case["edit"])})
            for new, old in cavity_pairs:
                a, b = entry.get(new), entry.get(old)
                entry[f"delta_{new}_{old}"] = None if a is None or b is None else {
                    name: a[name] - b[name] for name in ("L", "rim_mean_f", "kappa")
                    if a[name] is not None and b[name] is not None}
            table.append(entry)
            for new, old in image_pairs:
                a, b = images.get((new, alias, seed)), images.get((old, alias, seed))
                if a is None or b is None:
                    pairs.append({"alias": alias, "seed": seed, "new": new, "old": old, "status": "MISSING_OUTPUT"})
                    continue
                pairs.append({"alias": alias, "seed": seed, "new": new, "old": old,
                              "rim": rim_decomposition(a, b, case["rim"], case["shells"], case["level"]),
                              "outside_pieces_and_shells": change_outside_pieces(
                                  a, b, case["valid"], case["edit"], case["pieces"], case["shells"], case["level"])})
    return {"cavity": table, "changes": pairs, "pieces": pieces, "other": others,
            "note": ("descriptive only (card A5.3): no threshold is added and nothing here decides; a cause is never "
                     "read from the intersection alone")}


def j2_replication(rows_r1, rows_r2):
    """Card A5.3 ("Nếu J2 r2 không lặp lại lỗi r1, ghi rõ mức thay đổi giữa hai lần J2"): J2's primary images of r1
    and r2 side by side (L, rim, kappa, the absolute cavity status, each piece's signed contrast and ratio) with the
    changes r2 - r1. Descriptive only; r1's scores are read, never used as a control."""
    old, p1, m1 = KM._rows(rows_r1, "J2")
    new, p2, m2 = KM._rows(rows_r2, "J2")
    if p1 or m1 or p2 or m2:
        return {"status": "NOT_COMPARABLE", "reason": f"J2's primary outputs: r1 {p1 or m1}, r2 {p2 or m2}",
                "images": []}
    images = []
    for alias in ALIASES:
        for seed in DECISION_SEEDS:
            a, b = old[(alias, seed)], new[(alias, seed)]
            if not (a.get("finite") and b.get("finite")):
                images.append({"alias": alias, "seed": seed, "status": "NON_FINITE"})
                continue
            entry = {"alias": alias, "seed": seed, "status": "OK"}
            for name in ("L", "rim_mean_f", "kappa"):
                x, y = a["cavity"][name], b["cavity"][name]
                entry[name] = {"r1": x, "r2": y, "delta": None if x is None or y is None else y - x}
            entry["cavity_absolute"] = {"r1": (a.get("cavity_absolute") or {}).get("status"),
                                        "r2": (b.get("cavity_absolute") or {}).get("status")}
            if alias == "P1":
                ca = {c["component"]: c for c in a["image_at_components"]["components"] if c["status"] != "NA"}
                cb = {c["component"]: c for c in b["image_at_components"]["components"] if c["status"] != "NA"}
                entry["pieces"] = [{"component": c, "contrast_r1": ca[c]["output_contrast"],
                                    "contrast_r2": cb[c]["output_contrast"],
                                    "contrast_delta": cb[c]["output_contrast"] - ca[c]["output_contrast"],
                                    "ratio_r1": ca[c]["magnitude_ratio"], "ratio_r2": cb[c]["magnitude_ratio"]}
                                   for c in sorted(set(ca) & set(cb))]
            images.append(entry)
    return {"status": "OK", "images": images,
            "note": "descriptive only: training is not deterministic on CUDA; r1's J2 is never a control of r2"}
