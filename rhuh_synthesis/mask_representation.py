"""EXP-2026-019 Track C: does a mask representation carry small rET pieces through the frozen VAE?

CPU logic only (numpy/scipy, no torch): the variants named by the config, the fixed reference components and their
descriptors, the readouts of one decoded unit, and the two frozen decisions of the card (§Frozen evaluation, Track C).

Rules fixed before any decoding (card rev 2, 2026-12-12):

- A piece is a 26-connected 3D component of the reference ID 3 in the 1 mm frame: the scenario mask T inside the
  valid slab (r2's ``valid``), or the expert label of a real case over the whole volume. Components and their
  descriptors are computed once from the reference and locked before any VAE pass.
- Descriptors (not interchangeable): in-plane thickness ``2 * max(2D EDT) - 1`` mm over the component's slices (the
  rule of the 2026-12-11 r2 analysis: the widest voxel-centred disc that fits), 3D bounding box (mm), volume (mm3),
  and whether the component touches a face of its reference block (cut at the slab or frame edge).
- Per piece and variant: retention = share of its voxels decoded as ID 3 (a voxel the variant's crop does not cover
  decodes to background, so a piece outside the crop counts as lost and stays in the denominator); kept =
  retention >= 0.5; precision, Dice and excess volume of the decoded ID 3 attributed to it: the decoded 26-connected
  ID 3 components (within the unit's decision slices) that touch the piece, restricted to the voxels whose nearest
  reference piece it is.
- Per unit: false ID 3 (ml) in the valid region outside the reference pieces on the decision slices, and separately
  on slices whose ID 3 reference is empty (scenario masks C and E on the whole slab, T's piece-free slab slices;
  a real case's labelled slices without rET); per-class Dice inside the valid region.
- Decisions, each on its own: REPRESENTATION_GE3MM (pieces >= 3 mm thick in plane) and TINY_COMPONENT_PRESERVATION
  (< 3 mm). A variant passes when, on the selection set (accepted-TRAIN real pieces and r2 scenario pieces, the
  declared development set), all hold at once: >= 90% of the pieces kept; median per-piece Dice >= 0.7; median
  false ID 3 per unit <= 0.02 ml (both readouts); ID 1 (mask C) and ID 2 (mask E; real ID 2) Dice drop vs R0 <= 0.02,
  median over cases. Fewer than 3 pieces in the class: INCONCLUSIVE. R-dec, trained on TRAIN, must also pass on the
  scenario pieces alone. The cheapest passing variant is named in the order R-thr (highest threshold first) -> R-dec
  -> R-crop128 -> R-crop96 -> R-sdf; else NONE_PASSES with the best variant and its trade-off. Passing says the
  representation carries the pieces; it says nothing about image-label pairing.

These are engineering thresholds fixed before the run, not clinical margins.
"""

import numpy as np
from scipy import ndimage

FULL = np.ones((3, 3, 3), bool)
CAVITY_ID, OEDEMA_ID, RET_ID = 1, 2, 3
DECISIONS = ("REPRESENTATION_GE3MM", "TINY_COMPONENT_PRESERVATION")
DECISION_CLASS = {"REPRESENTATION_GE3MM": "ge3mm", "TINY_COMPONENT_PRESERVATION": "lt3mm"}
SCENARIO_MASKS = ("C", "E", "T")
SETS = ("train", "scenario", "val", "audit")
SELECTION_SETS = ("train", "scenario")


# ------------------------------------------------------------------------------------------------ config ----

def validate_config(cfg):
    """Check the Track C config's variants, order and rule; returns ``cfg``."""
    variants, crops = cfg["variants"], cfg["crops"]
    if "R0" not in variants or variants["R0"] != {"kind": "vae", "crop": "crop192", "code": "binary"}:
        raise ValueError("R0 must be the 192 mm binary class-separated code")
    for name, spec in variants.items():
        kind = spec["kind"]
        if kind == "vae":
            if spec["crop"] not in crops or spec["code"] not in ("binary", "sdf"):
                raise ValueError(f"{name}: unknown crop or code")
            if spec["code"] == "sdf" and not (spec["tau_mm"] > 0 and spec["bias_mm"] >= 0):
                raise ValueError(f"{name}: tau must be positive and the bias non-negative")
            if spec["code"] == "sdf" and spec["crop"] != "crop192":
                raise ValueError(f"{name}: the SDF variants keep R0's crop (one change at a time)")
            if spec["code"] == "binary" and name != "R0" and spec["crop"] == "crop192":
                raise ValueError(f"{name}: a binary VAE variant on R0's crop is R0 itself")
        elif kind == "threshold":
            if spec["source"] != "R0" or len(spec["thresholds"]) != 3:
                raise ValueError(f"{name}: a threshold variant decodes R0's VAE output with three thresholds")
            if [float(t) for t in spec["thresholds"][:2]] != [0.5, 0.5]:
                raise ValueError(f"{name}: only ID 3's threshold changes")
        elif kind == "decoder":
            if spec["source"] != "R0":
                raise ValueError(f"{name}: the learned decoder reads R0's latents")
        else:
            raise ValueError(f"{name}: unknown kind {kind!r}")
    for name, crop in crops.items():
        if crop["centre"] not in ("pre_foreground_bbox", "core_centroid"):
            raise ValueError(f"crop {name}: unknown centre rule")
    if crops["crop192"] != {"crop_mm": 192.0, "centre": "pre_foreground_bbox"}:
        raise ValueError("crop192 must be K1's working grid (192 mm, pre-op foreground centre)")
    order = [name for group in cfg["selection_order"] for name in group]
    if sorted(order) != sorted(n for n in variants if n != "R0") or len(set(order)) != len(order):
        raise ValueError("The selection order must name every variant except R0 exactly once")
    thresholds = [variants[n]["thresholds"][2] for n in cfg["selection_order"][0]]
    if [variants[n]["kind"] for n in cfg["selection_order"][0]] != ["threshold"] * len(thresholds) \
            or thresholds != sorted(thresholds, reverse=True):
        raise ValueError("The first group is R-thr, highest ID 3 threshold first")
    rule = cfg["rule"]
    for key in ("thickness_split_mm", "kept_retention", "kept_share_min", "median_dice_min", "median_fp_ml_max",
                "id_dice_drop_max", "min_components"):
        if key not in rule:
            raise ValueError(f"rule.{key} is missing")
    parity = cfg["parity"]
    if not 0 < parity["block_below"] <= parity["flag_below"] <= 1:
        raise ValueError("parity thresholds out of order")
    return cfg


def variant_names(cfg):
    """Variants in report order: R0 first, then the selection order."""
    return ["R0"] + [name for group in cfg["selection_order"] for name in group]


# -------------------------------------------------------------------------------------------- components ----

def _dice(a, b):
    """Dice of two masks; None when both are empty (as ``skeleton_test.dice``)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int((a & b).sum()) / total


def in_plane_thickness_mm(component_zyx, pixel_mm=1.0):
    """``(2 * max 2D EDT - 1) * pixel_mm`` over the component's slices: a one-voxel line is 1 mm thick."""
    component = np.asarray(component_zyx, bool)
    best = 0.0
    for z in np.flatnonzero(component.any(axis=(1, 2))):
        padded = np.pad(component[z], 1)  # the bounding box edge is not background to the EDT unless padded
        best = max(best, float(ndimage.distance_transform_edt(padded).max()))
    if best == 0.0:
        raise ValueError("Empty component")
    return (2.0 * best - 1.0) * float(pixel_mm)


def component_table(reference_zyx, spacing_zyx, *, split_mm=3.0):
    """``(labels, rows)``: the 26-connected components of a boolean reference and their descriptors.

    ``labels`` is the int32 label volume (component ``k`` = ``rows[k - 1]``). Rows hold ``index``, ``voxels``,
    ``volume_mm3``, ``bbox_mm`` (Z, Y, X extents), ``slices``, ``in_plane_thickness_mm``, ``thickness_class``
    (``ge3mm`` or ``lt3mm`` against ``split_mm``) and ``cut_at_edge`` (the component touches a face of the block).
    """
    reference = np.asarray(reference_zyx, bool)
    if reference.ndim != 3:
        raise ValueError("reference_zyx must be [Z, Y, X]")
    spacing = [float(s) for s in spacing_zyx]
    if spacing[1] != spacing[2]:
        raise ValueError("In-plane thickness needs equal Y and X spacing")
    labels, count = ndimage.label(reference, structure=FULL)
    labels = labels.astype(np.int32)
    rows = []
    for k, box in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[box] == k
        extent = [s.stop - s.start for s in box]
        thickness = in_plane_thickness_mm(component, spacing[1])
        touches = any(s.start == 0 or s.stop == n for s, n in zip(box, reference.shape))
        rows.append({"index": k, "voxels": int(component.sum()),
                     "volume_mm3": round(float(component.sum()) * float(np.prod(spacing)), 6),
                     "bbox_mm": [round(e * s, 6) for e, s in zip(extent, spacing)], "slices": int(extent[0]),
                     "in_plane_thickness_mm": round(thickness, 6),
                     "thickness_class": "ge3mm" if thickness >= float(split_mm) else "lt3mm",
                     "cut_at_edge": bool(touches)})
    if len(rows) != count:
        raise ValueError("Component bookkeeping failed")
    return labels, rows


def component_readouts(ref_labels, count, decoded_ret, scope, *, spacing_zyx, voxel_ml, covered_yx=None,
                       kept_retention=0.5):
    """Per reference piece: retention, kept, precision, Dice and excess volume of the decoded ID 3 attributed to it.

    ``decoded_ret`` counts only inside ``scope`` (the unit's decision slices). A decoded 26-connected component that
    touches several pieces is split between them by nearest piece. ``covered_yx`` (the variant's crop coverage)
    adds each piece's share of voxels outside the crop.
    """
    ref_labels = np.asarray(ref_labels)
    decoded = np.asarray(decoded_ret, bool) & np.asarray(scope, bool)
    out = []
    if count == 0:
        return out
    dec_labels, _ = ndimage.label(decoded, structure=FULL)
    reference = ref_labels > 0
    touching = np.unique(dec_labels[reference & decoded])
    touching = touching[touching > 0]
    attributed = np.isin(dec_labels, touching) if touching.size else np.zeros(decoded.shape, bool)
    owner = np.zeros(ref_labels.shape, np.int32)
    region = reference | attributed
    box = ndimage.find_objects(region.astype(np.int8))[0]
    box = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(box, region.shape))
    _, nearest = ndimage.distance_transform_edt(ref_labels[box] == 0, sampling=[float(s) for s in spacing_zyx],
                                                return_indices=True)
    owner[box] = ref_labels[box][tuple(nearest)]
    for k in range(1, count + 1):
        piece = ref_labels == k
        voxels = int(piece.sum())
        mine = attributed & (owner == k)
        hit = int((decoded & piece).sum())
        overlap = int((mine & piece).sum())
        size = int(mine.sum())
        retention = hit / voxels
        row = {"index": k, "retention": round(retention, 6), "kept": bool(retention >= kept_retention),
               "precision": None if size == 0 else round(overlap / size, 6),
               "dice": round(2.0 * overlap / (size + voxels), 6),
               "excess_ml": round((size - overlap) * float(voxel_ml), 6)}
        if covered_yx is not None:
            _, rows_, cols = np.nonzero(piece)
            row["outside_crop_share"] = round(float((~np.asarray(covered_yx, bool)[rows_, cols]).mean()), 6)
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------- units ----

def scenario_unit(label, geometry, *, spacing_zyx, voxel_ml):
    """One r2 scenario case: the slab masks C, E, T, ``valid``, the slab core, the fixed pieces (mask T's ID 3
    inside ``valid``) and the slices whose ID 3 reference is empty."""
    valid = np.asarray(geometry["valid"], bool)
    masks = {name: np.asarray(geometry[f"mask_{name}"], np.uint8) for name in SCENARIO_MASKS}
    for name in SCENARIO_MASKS:
        if masks[name].shape != valid.shape:
            raise ValueError(f"{label}: mask {name} and valid differ in shape")
    if (masks["C"] == RET_ID).any() or (masks["E"] == RET_ID).any():
        raise ValueError(f"{label}: masks C and E must not hold ID 3")
    ret = (masks["T"] == RET_ID) & valid
    labels, rows = component_table(ret, spacing_zyx)
    return {"key": f"scenario/{label}", "set": "scenario", "label": label, "masks": masks, "valid": valid,
            "core": np.asarray(geometry["core"], bool), "ret_mask": "T", "ret": ret, "ref_labels": labels,
            "components": rows, "decision_z": np.ones(valid.shape[0], bool),
            "empty_z": ~ret.any(axis=(1, 2)), "encode_z": np.ones(valid.shape[0], bool),
            "spacing_zyx": [float(s) for s in spacing_zyx], "voxel_ml": float(voxel_ml),
            "ret_outside_valid_voxels": int(((masks["T"] == RET_ID) & ~valid).sum())}


def real_unit(set_name, label, post_label, pre_label, *, spacing_zyx, voxel_ml):
    """One real case: the expert post-op label (IDs 0, 2, 3), its pieces over the whole volume, the decision slices
    (every slice with ID 3), the encoded slices (every labelled slice) and the labelled slices without ID 3."""
    from .scaffold import core_mask

    post_label = np.asarray(post_label, np.uint8)
    unexpected = np.setdiff1d(np.unique(post_label), (0, OEDEMA_ID, RET_ID))
    if unexpected.size:
        raise ValueError(f"{label}: the expert label holds IDs {unexpected.tolist()} outside 0, 2, 3")
    ret = post_label == RET_ID
    if not ret.any():
        raise ValueError(f"{label}: no rET")
    labels, rows = component_table(ret, spacing_zyx)
    labelled = (post_label > 0).any(axis=(1, 2))
    decision = ret.any(axis=(1, 2))
    return {"key": f"{set_name}/{label}", "set": set_name, "label": label, "masks": {"real": post_label},
            "valid": None, "core": core_mask(pre_label), "ret_mask": "real", "ret": ret, "ref_labels": labels,
            "components": rows, "decision_z": decision, "empty_z": labelled & ~decision, "encode_z": labelled,
            "spacing_zyx": [float(s) for s in spacing_zyx], "voxel_ml": float(voxel_ml),
            "ret_outside_valid_voxels": 0}


def unit_valid(unit, covered192_yx):
    """The unit's valid region: r2's ``valid`` for a scenario slab; R0's crop coverage on every slice of a real case."""
    if unit["valid"] is not None:
        return unit["valid"]
    shape = unit["masks"]["real"].shape
    return np.broadcast_to(np.asarray(covered192_yx, bool)[None], shape)


def locked_inputs(unit):
    """The part of a unit locked before decoding: counts, slices and component descriptors (no voxel data)."""
    return {"key": unit["key"], "set": unit["set"], "label": unit["label"], "components": unit["components"],
            "decision_slices": int(np.sum(unit["decision_z"])), "encoded_slices": int(np.sum(unit["encode_z"])),
            "empty_ret_slices": int(np.sum(unit["empty_z"])), "ret_voxels": int(unit["ret"].sum()),
            "ret_outside_valid_voxels": unit["ret_outside_valid_voxels"]}


# ---------------------------------------------------------------------------------------------- readouts ----

def _slices_mask(z_flags, shape):
    return np.broadcast_to(np.asarray(z_flags, bool)[:, None, None], shape)


def unit_readout(unit, decoded, *, valid, covered_yx, kept_retention=0.5):
    """Readouts of one decoded unit for one variant. ``decoded`` maps each of the unit's masks (C, E, T or ``real``)
    to a uint8 label volume in the unit's frame block; ``valid`` from ``unit_valid``; ``covered_yx`` the variant's
    crop coverage."""
    spacing, voxel_ml = unit["spacing_zyx"], unit["voxel_ml"]
    shape = unit["ret"].shape
    valid = np.asarray(valid, bool)
    decision = _slices_mask(unit["decision_z"], shape)
    empty = _slices_mask(unit["empty_z"], shape)
    for name, volume in decoded.items():
        if np.asarray(volume).shape != shape:
            raise ValueError(f"{unit['key']}: decoded {name} has another shape")
    ret_decoded = np.asarray(decoded[unit["ret_mask"]]) == RET_ID
    out = {"key": unit["key"], "set": unit["set"],
           "pieces": component_readouts(unit["ref_labels"], len(unit["components"]), ret_decoded, decision,
                                        spacing_zyx=spacing, voxel_ml=voxel_ml, covered_yx=covered_yx,
                                        kept_retention=kept_retention),
           "fp_ret_valid_ml": round(float((ret_decoded & valid & decision & ~unit["ret"]).sum()) * voxel_ml, 6),
           "fp_ret_all_ml": round(float((ret_decoded & decision & ~unit["ret"]).sum()) * voxel_ml, 6),
           "dice": {}}
    empty_parts = {}
    if unit["set"] == "scenario":
        empty_parts["T_piece_free_slices"] = float((ret_decoded & valid & empty).sum()) * voxel_ml
        for name in ("C", "E"):
            empty_parts[f"{name}_whole_slab"] = float(((np.asarray(decoded[name]) == RET_ID) & valid).sum()) * voxel_ml
        for name in SCENARIO_MASKS:
            requested, got = unit["masks"][name], np.asarray(decoded[name])
            for class_id in (CAVITY_ID, OEDEMA_ID, RET_ID):
                if (requested == class_id).any():
                    value = _dice((requested == class_id) & valid, (got == class_id) & valid)
                    out["dice"][f"ID{class_id}_{name}"] = None if value is None else round(value, 6)
    else:
        if unit["empty_z"].any():
            empty_parts["labelled_slices_without_rET"] = float((ret_decoded & valid & empty).sum()) * voxel_ml
        requested, got = unit["masks"]["real"], np.asarray(decoded["real"])
        for class_id in (OEDEMA_ID, RET_ID):
            value = _dice((requested == class_id) & valid & decision, (got == class_id) & valid & decision)
            out["dice"][f"ID{class_id}_real"] = None if value is None else round(value, 6)
    out["fp_ret_empty_ml"] = {k: round(v, 6) for k, v in empty_parts.items()}
    out["fp_ret_empty_max_ml"] = None if not empty_parts else round(max(empty_parts.values()), 6)
    return out


# ------------------------------------------------------------------------------------------------- rules ----

def _median(values):
    values = [v for v in values if v is not None]
    return None if not values else float(np.median(values))


def _drops(readouts, reference, key):
    """Per-case Dice drop ``R0 - variant`` for ``key`` over units that hold it in both."""
    out = []
    for unit_key, readout in readouts.items():
        base = reference.get(unit_key, {}).get("dice", {}).get(key)
        mine = readout.get("dice", {}).get(key)
        if base is not None and mine is not None:
            out.append(base - mine)
        elif base is not None and mine is None:
            out.append(base)  # the class vanished: the whole Dice is lost
    return out


def rule_result(units, readouts, r0_readouts, thickness_class, rule, *, sets):
    """One decision for one variant on ``sets``: the condition values, ``pass`` and ``inconclusive``.

    ``units``: ``{key: locked unit inputs}``; ``readouts``/``r0_readouts``: ``{key: unit_readout}`` of the variant
    and of R0. A condition that cannot be evaluated is not met.
    """
    chosen = [key for key, unit in units.items() if unit["set"] in sets]
    pieces = []
    for key in chosen:
        if key not in readouts:
            return {"status": "MISSING_UNIT", "missing": key, "pass": False, "inconclusive": False}
        classes = {row["index"]: row["thickness_class"] for row in units[key]["components"]}
        pieces += [row for row in readouts[key]["pieces"] if classes[row["index"]] == thickness_class]
    result = {"sets": sorted(sets), "pieces": len(pieces), "units": len(chosen)}
    if len(pieces) < rule["min_components"]:
        return {**result, "status": "INCONCLUSIVE", "pass": False, "inconclusive": True}
    kept = float(np.mean([row["kept"] for row in pieces]))
    median_dice = _median([row["dice"] for row in pieces])
    fp_valid = _median([readouts[key]["fp_ret_valid_ml"] for key in chosen])
    fp_empty = _median([readouts[key]["fp_ret_empty_max_ml"] for key in chosen])
    on = lambda name: {k: readouts[k] for k in chosen if units[k]["set"] == name}
    id1 = _median(_drops(on("scenario"), r0_readouts, "ID1_C")) if "scenario" in sets else 0.0
    id2_scen = _median(_drops(on("scenario"), r0_readouts, "ID2_E")) if "scenario" in sets else 0.0
    id2_real = _median(_drops(on("train"), r0_readouts, "ID2_real")) if "train" in sets else 0.0
    conditions = {
        "kept_share": kept >= rule["kept_share_min"],
        "median_dice": median_dice is not None and median_dice >= rule["median_dice_min"],
        "median_fp_valid": fp_valid is not None and fp_valid <= rule["median_fp_ml_max"],
        "median_fp_empty": fp_empty is not None and fp_empty <= rule["median_fp_ml_max"],
        "id1_drop_mask_C": id1 is not None and id1 <= rule["id_dice_drop_max"],
        "id2_drop_mask_E": id2_scen is not None and id2_scen <= rule["id_dice_drop_max"],
        "id2_drop_real": id2_real is not None and id2_real <= rule["id_dice_drop_max"],
    }
    result.update(status="EVALUATED", kept_share=round(kept, 6), kept=int(sum(row["kept"] for row in pieces)),
                  median_dice=None if median_dice is None else round(median_dice, 6),
                  median_fp_valid_ml=None if fp_valid is None else round(fp_valid, 6),
                  median_fp_empty_ml=None if fp_empty is None else round(fp_empty, 6),
                  median_id1_drop_mask_C=None if id1 is None else round(id1, 6),
                  median_id2_drop_mask_E=None if id2_scen is None else round(id2_scen, 6),
                  median_id2_drop_real=None if id2_real is None else round(id2_real, 6),
                  conditions=conditions, met=int(sum(conditions.values())))
    return {**result, "pass": all(conditions.values()), "inconclusive": False}


def variant_decision(units, readouts, r0_readouts, decision, rule, *, scenario_only_too=False):
    """A variant's result for one decision on the selection set; R-dec adds the scenario-only check."""
    thickness_class = DECISION_CLASS[decision]
    full = rule_result(units, readouts, r0_readouts, thickness_class, rule, sets=SELECTION_SETS)
    out = {"selection": full, "pass": full["pass"]}
    if scenario_only_too:
        scenario = rule_result(units, readouts, r0_readouts, thickness_class, rule, sets=("scenario",))
        out["scenario_only"] = scenario
        out["pass"] = full["pass"] and scenario["pass"]
        out["train_part"] = "in-sample (the decoder learned the TRAIN masks)"
    return out


def _score(result):
    selection = result["selection"]
    if selection.get("status") != "EVALUATED":
        return (-1, -1.0, -1.0, 0.0)
    return (selection["met"], selection["kept_share"], selection["median_dice"] or 0.0,
            -(selection["median_fp_valid_ml"] or 0.0))


def decide(units, results_by_variant, cfg, *, blocked=None):
    """The two decision labels from ``{variant: {decision: variant_decision(...)}}`` (card selection order).

    ``blocked`` maps variants that could not be evaluated to a reason; they are skipped in the order and listed.
    """
    blocked = dict(blocked or {})
    rule = cfg["rule"]
    out = {}
    for decision in DECISIONS:
        thickness_class = DECISION_CLASS[decision]
        selection_pieces = sum(1 for unit in units.values() if unit["set"] in SELECTION_SETS
                               for row in unit["components"] if row["thickness_class"] == thickness_class)
        entry = {"selection_pieces": selection_pieces, "blocked_variants": blocked,
                 "R0_passes": bool(results_by_variant.get("R0", {}).get(decision, {}).get("pass", False))}
        if selection_pieces < rule["min_components"]:
            out[decision] = {**entry, "label": "INCONCLUSIVE",
                             "reason": f"{selection_pieces} pieces in the selection set (< {rule['min_components']})"}
            continue
        if entry["R0_passes"]:  # no change is the cheapest; R0 is R-thr's 0.5 member, its highest threshold
            out[decision] = {**entry, "label": f"{decision}_R0", "variant": "R0",
                             "note": "the current representation already passes: no change needed"}
            continue
        chosen = None
        for group in cfg["selection_order"]:
            for name in group:
                if name in blocked or name not in results_by_variant:
                    continue
                if results_by_variant[name][decision]["pass"]:
                    chosen = name
                    break
            if chosen:
                break
        if chosen:
            out[decision] = {**entry, "label": f"{decision}_{chosen}", "variant": chosen}
            continue
        candidates = [name for group in cfg["selection_order"] for name in group
                      if name not in blocked and name in results_by_variant]
        best = max(candidates, key=lambda n: _score(results_by_variant[n][decision]), default=None)
        out[decision] = {**entry, "label": "NONE_PASSES", "best_variant": best,
                         "best_trade_off": None if best is None else results_by_variant[best][decision]}
    return out


# --------------------------------------------------------------------------------------------- summaries ----

def piece_groups(units, readouts_by_variant):
    """Kept / total per variant, set, thickness class and edge status (the card's separate denominators)."""
    table = []
    for variant, readouts in readouts_by_variant.items():
        groups = {}
        for key, unit in units.items():
            if key not in readouts:
                continue
            descriptors = {row["index"]: row for row in unit["components"]}
            for row in readouts[key]["pieces"]:
                d = descriptors[row["index"]]
                group = (unit["set"], d["thickness_class"], "cut_at_edge" if d["cut_at_edge"] else "complete")
                entry = groups.setdefault(group, {"pieces": 0, "kept": 0, "dice": []})
                entry["pieces"] += 1
                entry["kept"] += int(row["kept"])
                entry["dice"].append(row["dice"])
        for (set_name, thickness_class, edge), entry in sorted(groups.items()):
            table.append({"variant": variant, "set": set_name, "thickness": thickness_class, "edge": edge,
                          "pieces": entry["pieces"], "kept": entry["kept"],
                          "median_dice": round(float(np.median(entry["dice"])), 6)})
    return table
