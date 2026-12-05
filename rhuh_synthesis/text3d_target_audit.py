"""TRAIN-only target diagnostics for TEXT3D; never a parent-gate override.

Only declared POST anchor metadata, expert labels and the frozen weak reference
are read here. Neither a cavity centroid inferred from p nor a new target is
created. R_union and F are diagnostic domains, not replacements for R_delta.
"""

import math
import re
from collections.abc import Mapping

import numpy as np
from scipy import ndimage

from .centroid_geometry import centroid_ras, translate_template


def _valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _finite_point(value):
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return point.tolist() if point.shape == (3,) and np.isfinite(point).all() else None


def validate_anchor(record, *, source_npz_sha256):
    """Validate one private TRAIN anchor without importing legacy point files.

    Required repeat_placement schema: status=not_repeated, n_placements=1; or
    status=repeated, n_placements>=2 and a matching centres_ras_mm list. The
    caller validates the document version/frame and that its case has TRAIN
    role. Source binding uses the exact source NPZ SHA256 supplied by caller.
    """
    result = {"valid": False, "status": "MISSING_TRAIN_ANCHOR", "reasons": [],
              "centre_ras_mm": None, "provenance": None, "uncertainty_mm": None,
              "repeat_placement": None, "source_npz_sha256": None}
    if record is None:
        result["reasons"] = ["MISSING_TRAIN_ANCHOR"]
        return result
    if not isinstance(record, Mapping):
        result.update(status="INVALID_TRAIN_ANCHOR", reasons=["ANCHOR_MUST_BE_AN_OBJECT"])
        return result
    reasons = result["reasons"]
    point = _finite_point(record.get("centre_ras_mm"))
    if point is None:
        reasons.append("INVALID_ANCHOR_CENTRE_RAS_MM")
    if record.get("provenance") != "engineer_approximate":
        reasons.append("UNSUPPORTED_ANCHOR_PROVENANCE")
    uncertainty = record.get("uncertainty_mm")
    if (isinstance(uncertainty, bool) or not isinstance(uncertainty, (float, int))
            or not math.isfinite(uncertainty) or uncertainty <= 0):
        reasons.append("MISSING_OR_INVALID_ANCHOR_UNCERTAINTY")
    binding = record.get("source_npz_sha256")
    if not _valid_sha(source_npz_sha256):
        reasons.append("SOURCE_BINDING_NOT_PROVIDED")
    if not _valid_sha(binding) or (isinstance(source_npz_sha256, str)
                                  and str(binding).lower() != source_npz_sha256.lower()):
        reasons.append("ANCHOR_SOURCE_HASH_MISMATCH")
    repeat = record.get("repeat_placement")
    normalized_repeat = None
    if not isinstance(repeat, Mapping):
        reasons.append("MISSING_REPEAT_PLACEMENT_METADATA")
    else:
        status, count = repeat.get("status"), repeat.get("n_placements")
        integer_count = isinstance(count, int) and not isinstance(count, bool)
        if status == "not_repeated" and integer_count and count == 1:
            normalized_repeat = {"status": status, "n_placements": count}
        elif status == "repeated" and integer_count and count >= 2:
            values = repeat.get("centres_ras_mm")
            points = [_finite_point(item) for item in values] if isinstance(values, list) else []
            if len(points) != count or any(item is None for item in points):
                reasons.append("INVALID_REPEAT_PLACEMENT_CENTRES")
            else:
                coords = np.asarray(points)
                spread = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
                normalized_repeat = {"status": status, "n_placements": count,
                                     "centres_ras_mm": points,
                                     "max_pairwise_distance_mm": float(spread.max())}
        else:
            reasons.append("INVALID_REPEAT_PLACEMENT_METADATA")
    if reasons:
        result["status"] = "INVALID_TRAIN_ANCHOR"
        return result
    result.update(valid=True, status="VALID_TRAIN_ANCHOR", centre_ras_mm=point,
                  provenance="engineer_approximate", uncertainty_mm=float(uncertainty),
                  repeat_placement=normalized_repeat, source_npz_sha256=binding.lower())
    return result


def _binary(values, shape, name):
    array = np.asarray(values)
    if array.shape != shape or not np.isin(array, (0, 1)).all():
        raise ValueError(name + " must be binary and match the PRE ZYX shape")
    return array.astype(bool, copy=False)


def _dilate(mask, spacing, distance):
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return ndimage.distance_transform_edt(~mask, sampling=spacing) <= distance


def _coverage(target, region):
    if target is None:
        return {"target_voxels": None, "covered_voxels": None, "coverage": None,
                "reason": "REFERENCE_UNAVAILABLE"}
    total = int(target.sum())
    covered = int((target & region).sum())
    return {"target_voxels": total, "covered_voxels": covered,
            "coverage": covered / total if total else None,
            "reason": "" if total else "EMPTY_REFERENCE"}


def audit_target(arrays, p, *, delta_ras_mm, margin_mm=5., c_ref_threshold=.5,
                 min_coverage=.95, max_clip=.05):
    """Audit a declared TRAIN displacement against untouched weak/ID3 targets.

    Every reference voxel is in the denominator, including outside PRE support.
    A1 requires all weak C_ref voxels within R_delta and ID3 coverage>=.95.
    Missing p, anchor or POST label is explicit, never an empty-target success.
    The returned row cannot authorize neural training or a target amendment.
    """
    if (not np.isfinite(margin_mm) or margin_mm < 0
            or not np.isfinite(c_ref_threshold) or not 0 < c_ref_threshold <= 1
            or not np.isfinite(min_coverage) or not 0 < min_coverage <= 1
            or not np.isfinite(max_clip) or not 0 <= max_clip < 1):
        raise ValueError("Invalid target audit thresholds")
    pre = np.asarray(arrays["pre_label"])
    if (pre.ndim != 3 or not pre.size or pre.dtype.kind not in "iu"
            or not np.isin(pre, (0, 1, 2, 3)).all()):
        raise ValueError("PRE label must be integer ZYX with IDs0/1/2/3")
    support = _binary(arrays["pre_foreground"], pre.shape, "PRE foreground")
    affine = np.asarray(arrays["frame_affine"], float)
    core = np.isin(pre, (1, 3))
    result = {"status": "BLOCKED_PARENT_TARGET", "target_compatible": False,
              "training_ready": False, "scope": "TRAIN_ONLY_RETROSPECTIVE_TARGET_AUDIT",
              "reasons": [], "warnings": [], "delta_ras_mm": None,
              "anchor_provenance_checked": False,
              "parameters": {"q": 1., "margin_mm": float(margin_mm),
                             "old_search_upper_bound_mm": 2., "ramp_mm": 10.,
                             "c_ref_threshold": float(c_ref_threshold),
                             "ret_coverage_min": float(min_coverage),
                             "weak_c_ref_coverage_min": 1., "max_clip_fraction": float(max_clip)},
              "coverage": {}, "geometry": None, "search_region_diagnostics": None,
              "condition_support": None}
    reasons = result["reasons"]
    if not core.any():
        reasons.append("EMPTY_PRE_CORE")
        return result
    # Validates full physical affine independently of the declared POST point.
    result["pre_core_centre_ras_mm"] = centroid_ras(core, affine)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)[::-1]
    ret = None
    if "label" not in arrays:
        reasons.append("MISSING_POSTOP_EXPERT_LABEL")
    else:
        label = np.asarray(arrays["label"])
        if (label.shape != pre.shape or label.dtype.kind not in "iu"
                or not np.isin(label, (0, 1, 2, 3)).all()):
            reasons.append("INVALID_POSTOP_EXPERT_LABEL")
        else:
            ret = label == 3
            if (label == 1).any():
                reasons.append("POSTOP_LABEL_USES_RESERVED_CAVITY_ID")
    values, cref = None, None
    if p is None:
        reasons.append("MISSING_WEAK_REFERENCE")
    else:
        candidate = np.asarray(p)
        if (candidate.shape != pre.shape or not np.issubdtype(candidate.dtype, np.number)
                or np.iscomplexobj(candidate) or not np.isfinite(candidate).all()
                or candidate.min() < 0 or candidate.max() > 1):
            reasons.append("INVALID_WEAK_REFERENCE")
        else:
            values = candidate.astype(np.float32, copy=False)
            cref = values >= c_ref_threshold
            if not cref.any():
                reasons.append("EMPTY_WEAK_C_REF")
            if ret is not None and ((values > 0) & (label != 0)).any():
                reasons.append("WEAK_REFERENCE_OVERLAPS_EXPERT_LABEL")
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.
    result["references"] = {"pre_core_voxels": int(core.sum()),
                            "ret_voxels": None if ret is None else int(ret.sum()),
                            "weak_c_ref_voxels": None if cref is None else int(cref.sum()),
                            "p_nonzero_voxels": None if values is None else int(np.count_nonzero(values)),
                            "p_soft_ml": None if values is None else float(values.sum(dtype=np.float64)) * voxel_ml}
    original_raw = _dilate(core, spacing, margin_mm)
    original = original_raw & support
    result["coverage"]["original_R"] = {"voxels": int(original.sum()),
                                          "volume_ml": float(original.sum()) * voxel_ml,
                                          "ret": _coverage(ret, original),
                                          "weak_c_ref": _coverage(cref, original)}
    delta = _finite_point(delta_ras_mm)
    if delta is None:
        reasons.append("MISSING_TRAIN_ANCHOR" if delta_ras_mm is None else "INVALID_DECLARED_DISPLACEMENT")
        return result
    result["delta_ras_mm"] = delta
    moved, transform = translate_template(core, affine, delta)
    full = transform["unclipped_reference_voxels"]
    kept_in_support = int((moved & support).sum())
    unavailable = (full - kept_in_support) / full if full else None
    result["geometry"] = {**transform, "template_voxels_in_pre_support": kept_in_support,
                          "total_unavailable_template_fraction": unavailable,
                          "clip_denominator": "unclipped rasterized template before frame/PRE-support loss"}
    if unavailable is None or unavailable > max_clip:
        reasons.append("SHIFTED_TEMPLATE_CLIP_EXCEEDS_LIMIT")
    # Dilate before frame intersection: a shifted template outside the frame
    # can still have a physical margin reaching back inside it. Match the
    # production family builder instead of silently clipping that margin.
    pad = int(np.ceil(margin_mm / min(spacing))) + 2
    padded_core = np.pad(core, pad)
    padded_affine = affine.copy()
    padded_affine[:3, 3] -= padded_affine[:3, :3] @ np.full(3, pad)
    dilated_padded = _dilate(padded_core, spacing, margin_mm)
    moved_dilated, _ = translate_template(dilated_padded, padded_affine, delta)
    frame = tuple(slice(pad, pad + size) for size in core.shape)
    moved_raw = moved_dilated[frame]
    region = moved_raw & support
    union = original | region
    if "commonF" in arrays:
        field = _binary(arrays["commonF"], pre.shape, "Shared F")
        field_source = "CALLER_DECLARED_COMMON_F"
        if (field & ~support).any():
            reasons.append("COMMON_F_EXCEEDS_PRE_SUPPORT")
    else:
        field = _dilate(union, spacing, 10.) & support
        field_source = "PAIRWISE_ZERO_AND_DECLARED_SHIFT_PLUS_10MM_DIAGNOSTIC_ONLY"
    mask_domain = (_binary(arrays["mask_domain_U"], pre.shape, "Mask domain U")
                   if "mask_domain_U" in arrays else None)
    result["condition_support"] = {
        "shifted_R_voxels": int(region.sum()),
        "R_outside_F_voxels": int((region & ~field).sum()),
        "R_outside_U_voxels": None if mask_domain is None else int((region & ~mask_domain).sum()),
        "mask_domain_U_provided": mask_domain is not None,
        "scope": "DIAGNOSTIC_ONLY_NO_AUTOMATIC_PARENT_GATE_CHANGE"}
    domains = {"original_R": original, "shifted_R_raw": moved_raw,
               "shifted_R": region, "union_R_diagnostic_only": union, "shared_F": field}
    for name, domain in domains.items():
        result["coverage"][name] = {"voxels": int(domain.sum()),
                                     "volume_ml": float(domain.sum()) * voxel_ml,
                                     "ret": _coverage(ret, domain),
                                     "weak_c_ref": _coverage(cref, domain)}
    result["shared_F_source"] = field_source
    result["union_is_condition_fix"] = False
    shifted = result["coverage"]["shifted_R"]
    if cref is not None and (cref & ~region).any():
        reasons.append("WEAK_C_REF_NOT_FULLY_CONTAINED_IN_SHIFTED_R")
    ret_cov = shifted["ret"]["coverage"]
    if ret_cov is not None and ret_cov < min_coverage:
        reasons.append("ID3_COVERAGE_BELOW_LIMIT")
    old_bound = _dilate(core, spacing, 2.)
    outside = region & ~old_bound
    new_template = moved & ~old_bound
    diagnostics = {"old_search_definition": "PRE_CORE_PLUS_2MM_UPPER_BOUND_ONLY",
                   "old_search_caveat": "historical p also intersects scored/sequence foreground and expert label0",
                   "old_search_upper_bound_voxels": int(old_bound.sum()),
                   "shifted_R_outside_old_search_voxels": int(outside.sum()),
                   "shifted_template_outside_old_search_voxels": int(new_template.sum()),
                   "p_nonzero_outside_old_search": None, "p_max_outside_old_search": None,
                   "p_nonzero_in_shifted_R_outside_old_search": None,
                   "p_identically_zero_in_shifted_R_outside_old_search": None,
                   "p_identically_zero_in_new_template_region": None}
    if values is not None:
        beyond = values[~old_bound]
        diagnostics.update(p_nonzero_outside_old_search=int(np.count_nonzero(beyond)),
                           p_max_outside_old_search=float(beyond.max()) if len(beyond) else None,
                           p_nonzero_in_shifted_R_outside_old_search=int(np.count_nonzero(values[outside])),
                           p_identically_zero_in_shifted_R_outside_old_search=
                           bool(not np.any(values[outside])) if outside.any() else None,
                           p_identically_zero_in_new_template_region=
                           bool(not np.any(values[new_template])) if new_template.any() else None)
        if np.any(beyond):
            reasons.append("WEAK_REFERENCE_OUTSIDE_FROZEN_PRE_SEARCH_REQUIRES_AMENDMENT")
        if new_template.any() and not np.any(values[new_template]):
            result["warnings"].append("NEW_TEMPLATE_REGION_HAS_ONLY_BACKGROUND_CAVITY_SUPERVISION")
    result["search_region_diagnostics"] = diagnostics
    result["target_compatible"] = not reasons
    if not reasons:
        result["status"] = "TARGET_GEOMETRY_COMPATIBLE_PARENT_GATE_UNVERIFIED"
    return result


def summarize_dependencies(targetrows, parent_representation=None):
    """Summarize CPU evidence without accepting a self-attested parent PASS.

    This implementation does not validate any representation amendment. Even
    apparently compatible rows cannot advance beyond the parent dependency.
    A future audited implementation must bind an approved representation record.
    """
    rows = list(targetrows.values()) if isinstance(targetrows, Mapping) else list(targetrows)
    compatible = sum(isinstance(row, Mapping) and row.get("target_compatible") is True for row in rows)
    reasons = ["PARENT_REPRESENTATION_AMENDMENT_NOT_VERIFIED_BY_THIS_IMPLEMENTATION"]
    if not rows:
        reasons.append("NO_TARGET_AUDIT_ROWS")
    if compatible != len(rows):
        reasons.append("ONE_OR_MORE_PARENT_TARGET_DEPENDENCIES_UNRESOLVED")
    return {"status": "BLOCKED_PARENT_REPRESENTATION", "training_ready": False,
            "attempted_cases": len(rows), "target_geometry_compatible_cases": compatible,
            "parent_representation_claim_received": parent_representation is not None,
            "parent_pass_accepted": False, "reasons": reasons,
            "claim": "CPU_AUDIT_ONLY_NO_MODEL_OR_CLINICAL_VALIDATION"}
