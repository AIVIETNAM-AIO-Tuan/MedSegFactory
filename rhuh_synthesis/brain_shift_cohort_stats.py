"""Patient-level summaries of automatic image correspondences, not brain-shift GT.

Only complete patient differences are resampled. Failed cases and insufficient
affected-side groups remain explicit NA rows in attempted-cohort denominators.
"""

from collections import Counter

import numpy as np

PRIMARY_VARIANTS = ("t1ce_ncc7", "t1ce_descriptor7")


def _summary(vectors):
    values = np.asarray(vectors, float).reshape(-1, 3)
    if not np.isfinite(values).all():
        raise ValueError("Residual vectors must be finite")
    norms = np.linalg.norm(values, axis=1)
    return {"n": len(values), "median_mm": float(np.median(norms)) if len(values) else None,
            "p90_mm": float(np.percentile(norms, 90)) if len(values) else None,
            "median_ras_mm": np.median(values, axis=0).tolist() if len(values) else None}


def _side_proxy(pre_core, pre_fg, affine, dominance_threshold):
    core, foreground = np.asarray(pre_core, bool), np.asarray(pre_fg, bool)
    affine = np.asarray(affine, float)
    if (core.ndim != 3 or foreground.shape != core.shape or not core.any() or not foreground.any()
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[:3, :3], np.eye(3))
            or not np.allclose(affine[3], [0, 0, 0, 1])):
        raise ValueError("Side proxy needs nonempty same-grid masks and the frozen positive RAS 1 mm affine")
    midline = float(np.median(np.nonzero(foreground)[2] + affine[0, 3]))
    right_fraction = float(np.mean(np.nonzero(core)[2] + affine[0, 3] >= midline))
    left_fraction = 1.0 - right_fraction
    side = "left" if left_fraction >= dominance_threshold else "right" if right_fraction >= dominance_threshold else "both"
    return {"affected_side": side, "stratum": "bilateral_ambiguous_proxy" if side == "both" else "unilateral_proxy",
            "midline_R_mm": midline, "pre_core_left_fraction": left_fraction,
            "pre_core_right_fraction": right_fraction, "dominance_threshold": dominance_threshold,
            "meaning": "preoperative core distribution, not expert surgical laterality"}


def _affected(row, side):
    if side["affected_side"] == "both":
        return True
    location = "right" if row["p_ras_mm"][0] >= side["midline_R_mm"] else "left"
    return location == side["affected_side"]


def _groups(rows, side):
    rows = [row for row in rows if _affected(row, side)]
    return {"near": [r for r in rows if r["region"] == "near"],
            "far_fit": [r for r in rows if r["region"] == "far" and r["fit_block"]],
            "far_heldout": [r for r in rows if r["region"] == "far" and not r["fit_block"]]}


def _row_summary(rows, kind):
    key = f"{kind}_residual_ras_mm"
    return _summary([r[key] for r in rows if key in r])


def _difference(a, b, key):
    return float(a[key] - b[key]) if a[key] is not None and b[key] is not None else None


def _common_summary(first, second, side, minimum_points, qualified_methods):
    a = {tuple(r["p_zyx"]): r for r in first.get("analysis", {}).get("rows", []) if _affected(r, side)}
    b = {tuple(r["p_zyx"]): r for r in second.get("analysis", {}).get("rows", []) if _affected(r, side)}
    common = sorted(a.keys() & b.keys())
    result = {}
    for region in ("near", "far_heldout"):
        keys = [key for key in common if a[key]["region"] == ("near" if region == "near" else "far")
                and (region == "near" or not a[key]["fit_block"] and not b[key]["fit_block"])]
        disagreements = [np.linalg.norm(np.asarray(a[key]["q_ras_mm"]) - b[key]["q_ras_mm"]) for key in keys]
        result[region] = {"common_accepted": len(keys),
            "median_target_disagreement_mm": float(np.median(disagreements)) if keys else None,
            "p90_target_disagreement_mm": float(np.percentile(disagreements, 90)) if keys else None,
            "fraction_within_2mm": float(np.mean(np.asarray(disagreements) <= 2)) if keys else None,
            "ncc_rigid": _row_summary([a[key] for key in keys], "rigid"),
            "descriptor_rigid": _row_summary([b[key] for key in keys], "rigid")}
    adequate = all(result[group]["common_accepted"] >= minimum_points for group in result)
    result["coverage_status"] = "SUFFICIENT_COMMON_POINTS" if adequate else "INSUFFICIENT_COMMON_POINTS"
    result["minimum_points_per_group"] = minimum_points
    reasons = [f"{method}_case_endpoint_not_valid" for method, valid in qualified_methods.items() if not valid]
    for group in ("near", "far_heldout"):
        if result[group]["common_accepted"] < minimum_points:
            reasons.append(f"common_{group}_below_{minimum_points}")
    qualified = not reasons
    result["qualified_methods"] = dict(qualified_methods)
    result["qualification_na_reasons"] = reasons
    result["residual_endpoint_status"] = "VALID" if qualified else "NA"
    result["status"] = "QUALIFIED_RESIDUAL_ENDPOINT" if qualified else "DESCRIPTIVE_ONLY"
    result["descriptive_ncc_delta_median_mm"] = _difference(result["near"]["ncc_rigid"], result["far_heldout"]["ncc_rigid"], "median_mm")
    result["descriptive_descriptor_delta_median_mm"] = _difference(result["near"]["descriptor_rigid"], result["far_heldout"]["descriptor_rigid"], "median_mm")
    result["ncc_delta_median_mm"] = result["descriptive_ncc_delta_median_mm"] if qualified else None
    result["descriptor_delta_median_mm"] = result["descriptive_descriptor_delta_median_mm"] if qualified else None
    result["interpretation"] = "same accepted anchors; own far fits; agreement is not independent tissue validation"
    return result


def summarize_case(case, variants, calibration, pre_core, pre_fg, affine, *, minimum_points=8, cfg_stats=None):
    """Summarize each instrument on the actual affected-side near/far groups."""
    settings = dict(cfg_stats or {})
    minimum_points = settings.get("minimum_subgroup_points", minimum_points)
    dominance_threshold = settings.get("affected_side_fraction", .80)
    if not isinstance(minimum_points, int) or minimum_points < 1 or not .5 < dominance_threshold <= 1:
        raise ValueError("Positive subgroup count and affected-side fraction in (0.5,1] are required")
    side = _side_proxy(pre_core, pre_fg, affine, dominance_threshold)
    results = {}
    for name, unit in variants.items():
        analysis = unit.get("analysis", {})
        record = unit.get("record", {})
        rows = analysis.get("rows", [])
        groups = _groups(rows, side)
        summaries = {group: _row_summary(group_rows, "rigid") for group, group_rows in groups.items()}
        affine_summaries = {group: _row_summary(group_rows, "affine") for group, group_rows in groups.items()}
        raw_summaries = {group: _summary([np.asarray(r["q_ras_mm"]) - r["p_ras_mm"] for r in group_rows])
                         for group, group_rows in groups.items()}
        method = "descriptor" if "descriptor" in name else "ncc"
        calibrated = calibration.get(method) is True
        reasons = []
        if record.get("status") != "COMPLETE":
            reasons.append(f"matching_status:{record.get('status', 'MISSING')}")
        if analysis.get("status") != "COMPLETE":
            reasons.append(f"analysis_status:{analysis.get('status', 'MISSING')}")
        if analysis.get("rigid") is None:
            reasons.append("global_rigid_fit_unavailable")
        if not calibrated:
            reasons.append("case_instrument_calibration_not_passed")
        for group in ("near", "far_heldout"):
            if summaries[group]["n"] < minimum_points:
                reasons.append(f"affected_{group}_below_{minimum_points}")
        role = ("PRIMARY" if name == "t1ce_ncc7" else "SECONDARY_PRIMARY_INSTRUMENT"
                if name == "t1ce_descriptor7" else "UNCALIBRATED_SCALE_SENSITIVITY"
                if name.startswith("t1ce_") else "T1_CROSSCHECK_T1CE_CALIBRATION_SCOPE_LIMITED")
        result = {"status": "NA" if reasons else "VALID", "na_reasons": reasons, "role": role,
            "calibration_passed": calibrated, "calibration_scope": "preoperative T1ce identity/translation",
            "minimum_points_per_affected_group": minimum_points,
            "near": summaries["near"], "far_fit": summaries["far_fit"], "far_heldout": summaries["far_heldout"],
            "raw_vector_summaries": raw_summaries, "affine_summaries": affine_summaries,
            "accepted_group_counts": {group: len(group_rows) for group, group_rows in groups.items()},
            "matching_counts_all_hemispheres": record.get("counts", {}),
            "distance_coverage_all_hemispheres": unit.get("distance_coverage", {}),
            "delta_median_mm": None, "delta_p90_mm": None, "affine_delta_median_mm": None}
        # Always preserve descriptive differences; primary deltas remain NA when
        # calibration/actual subgroup adequacy fails, not silently set to zero.
        result["descriptive_delta_median_mm"] = _difference(summaries["near"], summaries["far_heldout"], "median_mm")
        if not reasons:
            result["delta_median_mm"] = result["descriptive_delta_median_mm"]
            result["delta_p90_mm"] = _difference(summaries["near"], summaries["far_heldout"], "p90_mm")
            result["affine_delta_median_mm"] = _difference(affine_summaries["near"], affine_summaries["far_heldout"], "median_mm")
        results[name] = result
    qualified_methods = {method: results.get(name, {}).get("status") == "VALID"
                         for method, name in zip(("ncc", "descriptor"), PRIMARY_VARIANTS, strict=True)}
    common = _common_summary(variants.get(PRIMARY_VARIANTS[0], {}), variants.get(PRIMARY_VARIANTS[1], {}),
                            side, minimum_points, qualified_methods)
    return {"case": case, "status": "CASE_SUMMARIZED", "side_proxy": side, "stratum": side["stratum"],
            "calibration": dict(calibration), "variants": results, "same_anchor_primary": common,
            "units": "mm in distributed pre-derived frame",
            "limitations": ["Affected side is a pre-core proxy", "Rejected tissue has unknown displacement",
                            "No clinical brain-shift ground truth; no causal gravity interpretation"]}


def _aggregate(cases, variant, settings, *, value_key="delta_median_mm", allow_screen=False):
    selected, excluded = [], []
    for case in cases:
        unit = case.get("variants", {}).get(variant, {})
        value = unit.get(value_key)
        if unit.get("status") == "VALID" and value is not None and np.isfinite(value):
            selected.append((case["case"], float(value)))
        else:
            excluded.append({"case": case["case"], "reasons": unit.get("na_reasons")
                or [str(case.get("reason", case.get("status", "MISSING_VARIANT")))]})
    values = np.asarray([v for _, v in selected], float)
    median = float(np.median(values)) if values.size else None
    interval = None
    if values.size >= settings["minimum_ci_patients"]:
        rng = np.random.default_rng(settings["seed"])
        draws = rng.integers(len(values), size=(settings["bootstrap_resamples"], len(values)))
        interval = np.percentile(np.median(values[draws], axis=1), [2.5, 97.5]).tolist()
    return {"attempted_patients": len(cases), "eligible_patients": len(selected), "na_patients": len(excluded),
            "patient_values_mm": [{"case": key, "value_mm": value} for key, value in selected],
            "na_cases": excluded, "median_delta_mm": median, "ci95_mm": interval,
            "ci_status": "PATIENT_BOOTSTRAP_EXPLORATORY" if interval is not None else "NA_TOO_FEW_ELIGIBLE_PATIENTS",
            "positive_delta_patients": int((values > 0).sum()),
            "engineering_pattern_screen": (bool(interval is not None and median >= settings["practical_delta_mm"]
                                                and interval[0] > 0) if allow_screen else None),
            "screen_applicability": "PRIMARY_NEW_COHORT_ONLY" if allow_screen else "DESCRIPTIVE_SECONDARY_NO_DECISION",
            "screen_interpretation": "correspondence-pattern screen only; not biological validation or model promotion"}


def summarize_cohort(cases, cfg_stats=None):
    """Aggregate whole-patient differences; T12 is reference, never new replication."""
    settings = {"bootstrap_resamples": 10000, "seed": 20261204,
                "minimum_ci_patients": 8, "practical_delta_mm": 1.0, "reference_case": "T12"}
    settings.update(cfg_stats or {})
    if settings["bootstrap_resamples"] < 1 or settings["minimum_ci_patients"] < 1:
        raise ValueError("Bootstrap count and minimum patient count must be positive")
    ordered = sorted(cases, key=lambda row: row["case"])
    if len({row["case"] for row in ordered}) != len(ordered):
        raise ValueError("A patient alias cannot occur more than once in a cohort")
    expansion = [row for row in ordered if row["case"] != settings["reference_case"]]
    variants = sorted(set(PRIMARY_VARIANTS) | {name for row in ordered for name in row.get("variants", {})})
    main = {name: _aggregate(expansion, name, settings, allow_screen=name == "t1ce_ncc7") for name in variants}
    all_cases = {name: _aggregate(ordered, name, settings) for name in variants}
    eligible_both = [row for row in expansion if all(row.get("variants", {}).get(name, {}).get("status") == "VALID"
                                                    for name in PRIMARY_VARIANTS)]
    paired = {name: _aggregate(eligible_both, name, settings) for name in PRIMARY_VARIANTS}
    strata = {}
    for stratum in ("unilateral_proxy", "bilateral_ambiguous_proxy"):
        group = [row for row in expansion if row.get("side_proxy", {}).get("stratum") == stratum]
        strata[stratum] = {name: _aggregate(group, name, settings) for name in PRIMARY_VARIANTS}
    na_reasons = Counter(reason for row in expansion
        for reason in row.get("variants", {}).get("t1ce_ncc7", {}).get("na_reasons", []))
    technical = [row for row in ordered if row.get("status") != "CASE_SUMMARIZED"]
    secondary_readouts = {scope: {key: {name: _aggregate(group, name, settings, value_key=key)
                                       for name in variants}
                                  for key in ("delta_p90_mm", "affine_delta_median_mm")}
                          for scope, group in (("new_patients", expansion), ("all_patients_descriptive", ordered))}
    return {"status": "EXPLORATORY_DISTRIBUTED_FRAME_COHORT_AUDIT", "settings": settings,
            "attempted_all_patients": len(ordered), "attempted_new_patients": len(expansion),
            "reference_cases": [row["case"] for row in ordered if row["case"] == settings["reference_case"]],
            "primary_variant": "t1ce_ncc7", "new_patients": main, "all_patients_descriptive": all_cases,
            "same_eligible_patient_intersection": {"patients": [row["case"] for row in eligible_both], "variants": paired},
            "unilateral_only": strata["unilateral_proxy"],
            "secondary_readouts": secondary_readouts,
            "side_proxy_strata_new_patients": strata, "primary_na_reason_counts": dict(sorted(na_reasons.items())),
            "technical_failures": [{"case": row["case"], "status": row.get("status"), "reason": row.get("reason")}
                                   for row in technical],
            "inference": "Automatic local image-mismatch evidence, not a collapse distribution or brain-shift teacher",
            "training_changed": False, "D3_unlocked": False}
