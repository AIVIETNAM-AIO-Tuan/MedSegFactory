"""CPU-only, fixed-reference measurements for EXP-2026-018.

These two-TRAIN-patch capacity checks are not clinical validation. Arrays use
Z,Y,X order; spacing is in that order in millimetres. No patient selection,
file IO, model inference or averaging over an invented patient population is
performed here. Undefined quantities are JSON-safe None with explicit reasons.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
_DEFAULT_GATES = {
    "positive_id3_dice_min": 0.70,
    "component_recall_min": 0.50,
    "negative_id3_voxels_max": 10,
    "passing_seeds_min": 2,
    "contrast_min_abs": 0.05,
    "contrast_fraction_min": 0.50,
    "require_small_component_image_evidence": True,
}


def _volume(value: Any, name: str, *, image: bool = False) -> np.ndarray:
    result = np.asarray(value)
    if image and result.ndim == 4 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != 3 or not result.size:
        raise ValueError(f"{name} must be a nonempty [Z,Y,X] volume")
    return result


def _mask(value: Any, name: str) -> np.ndarray:
    result = _volume(value, name)
    if result.dtype != np.bool_ and (
        not np.issubdtype(result.dtype, np.integer)
        or not np.isin(result, (0, 1)).all()
    ):
        raise ValueError(f"{name} must be boolean or integer 0/1")
    return result.astype(bool, copy=False)


def _labels(value: Any, name: str) -> np.ndarray:
    result = _volume(value, name)
    if not np.issubdtype(result.dtype, np.integer) or not np.isin(
        result, (0, 1, 2, 3)
    ).all():
        raise ValueError(f"{name} must contain integer class IDs 0,1,2,3")
    return result


def _spacing(value: Sequence[float]) -> tuple[float, float, float]:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("spacing must be three positive finite Z,Y,X values")
    return tuple(float(item) for item in result)


def _dice(pred: np.ndarray, ref: np.ndarray) -> float | None:
    total = int(pred.sum()) + int(ref.sum())
    return 2.0 * int((pred & ref).sum()) / total if total else None


def _mean(image: np.ndarray, region: np.ndarray) -> float | None:
    return float(image[region].mean()) if region.any() else None


def _components(
    pred: np.ndarray,
    ref: np.ndarray,
    valid: np.ndarray,
    spacing: tuple[float, float, float],
    complete_component_masks: Sequence[np.ndarray] | None,
    small_component_max_mm: float,
) -> tuple[list[dict[str, Any]], int, int]:
    labeled, count = ndimage.label(ref, structure=_CONNECTIVITY)
    explicit_ids: set[int] | None = None
    if complete_component_masks is not None:
        explicit_ids = set()
        for index, value in enumerate(complete_component_masks):
            mask = _mask(value, f"complete_component_masks[{index}]")
            if mask.shape != ref.shape or not mask.any() or (mask & ~ref).any():
                raise ValueError("complete component masks must be nonempty ID3 subsets")
            ids = np.unique(labeled[mask])
            if len(ids) != 1 or not np.array_equal(mask, labeled == ids[0]):
                raise ValueError("a complete component mask must equal one ID3 component")
            component_id = int(ids[0])
            if component_id in explicit_ids:
                raise ValueError("complete component masks must not be duplicated")
            explicit_ids.add(component_id)
    invalid_neighbour = ndimage.binary_dilation(~valid, structure=_CONNECTIVITY)
    rows: list[dict[str, Any]] = []
    for component_id in range(1, count + 1):
        mask = labeled == component_id
        coords = np.argwhere(mask)
        spans = (coords.max(axis=0) - coords.min(axis=0) + 1) * spacing
        edge = bool(((coords == 0) | (coords == np.asarray(ref.shape) - 1)).any())
        invalid_edge = bool((mask & invalid_neighbour).any())
        # Explicit masks have full-volume provenance; otherwise be conservative.
        complete = component_id in (explicit_ids or set()) or not (edge or invalid_edge)
        small = bool(spans[1] < small_component_max_mm and spans[2] < small_component_max_mm)
        selected = complete and small and (
            explicit_ids is None or component_id in explicit_ids
        )
        voxels = int(mask.sum())
        overlap = int((mask & pred).sum())
        rows.append({
            "component_id": component_id,
            "target_voxels": voxels,
            "target_volume_ml": voxels * math.prod(spacing) / 1000.0,
            "bbox_span_mm_zyx": [float(item) for item in spans],
            "touches_patch_edge": edge,
            "touches_invalid_boundary": invalid_edge,
            "complete": complete,
            "complete_source": "FULL_VOLUME_PROVENANCE" if component_id in (explicit_ids or set())
            else "CONSERVATIVE_PATCH_INTERIOR" if complete else "TRUNCATION_POSSIBLE",
            "small_xy_strict": small,
            "selected_small_complete": selected,
            "overlap_voxels": overlap,
            "overlap_recall": overlap / voxels,
        })
    pred_labeled, pred_count = ndimage.label(pred, structure=_CONNECTIVITY)
    overlapping_pred_count = len(np.unique(pred_labeled[ref & pred])) if (ref & pred).any() else 0
    return rows, int(pred_count), overlapping_pred_count


def score_pair(
    image01: Any,
    labels: Any,
    targetpost: Any,
    targetlabels: Any,
    preimage: Any,
    valid: Any,
    spacing: Sequence[float] = (1, 1, 1),
    *,
    complete_component_masks: Sequence[np.ndarray] | None = None,
    small_component_max_mm: float = 3.0,
) -> dict[str, Any]:
    """Measure a generated pair against fixed TRAIN target regions.

    Small means strictly less than 3 mm on BOTH in-plane bounding-box spans,
    including voxel extent, not a voxel-count or diameter threshold. Supplied
    complete_component_masks identify selected complete components using source
    volume provenance. Without them, patch/valid-boundary components are not
    called complete. ID3 Dice on an empty reference is None; its false positives
    remain explicitly measurable and cannot yield positive-case Dice success.

    The shell has centre distances 2 <= d <= 4 mm from reference ID3, includes
    only valid target-background voxels, and never depends on generated labels.
    Contrast is only a fixed-region intensity check, not a clinical tissue test.
    """
    pred_labels = _labels(labels, "labels")
    ref_labels = _labels(targetlabels, "targetlabels")
    support = _mask(valid, "valid")
    spatial_spacing = _spacing(spacing)
    if not math.isfinite(small_component_max_mm) or small_component_max_mm <= 0:
        raise ValueError("small_component_max_mm must be positive and finite")
    images = {
        name: _volume(value, name, image=True).astype(np.float64, copy=False)
        for name, value in (("image01", image01), ("targetpost", targetpost), ("preimage", preimage))
    }
    if len({array.shape for array in [pred_labels, ref_labels, support, *images.values()]}) != 1:
        raise ValueError("all arrays must have identical spatial shapes")
    if not support.any():
        raise ValueError("valid support must not be empty")
    for name, image in images.items():
        if not np.isfinite(image[support]).all():
            raise ValueError(f"{name} has nonfinite values in valid support")
        if ((image[support] < -1e-6) | (image[support] > 1 + 1e-6)).any():
            raise ValueError(f"{name} must use normalized [0,1] intensities")
    image, target, pre = (images[name] for name in ("image01", "targetpost", "preimage"))
    pred, ref = (pred_labels == 3) & support, (ref_labels == 3) & support
    voxel_ml = math.prod(spatial_spacing) / 1000.0
    components, n_pred, n_pred_overlap = _components(
        pred, ref, support, spatial_spacing, complete_component_masks, small_component_max_mm
    )
    full = [row for row in components if row["complete"]]
    selected = [row for row in components if row["selected_small_complete"]]
    # Descriptive per-component image evidence supplements the frozen all-ID3
    # gate. This exposes a tiny component disappearing despite a good aggregate.
    component_map, _ = ndimage.label(ref, structure=_CONNECTIVITY)
    for row in components:
        region = component_map == row["component_id"]
        region_distance = ndimage.distance_transform_edt(~region, sampling=spatial_spacing)
        region_shell = support & (ref_labels == 0) & (region_distance >= 2 - 1e-9) & (region_distance <= 4 + 1e-9)
        target_delta = float(target[region].mean() - target[region_shell].mean()) if region_shell.any() else None
        image_delta = float(image[region].mean() - image[region_shell].mean()) if region_shell.any() else None
        row.update({
            "image_mae": _mean(np.abs(image - target), region),
            "pre_mae": _mean(np.abs(pre - target), region),
            "shell_voxels": int(region_shell.sum()),
            "target_shell_contrast": target_delta,
            "image_shell_contrast": image_delta,
            "contrast_identifiable": target_delta is not None and abs(target_delta) >= 0.05,
            "contrast_fraction": image_delta / target_delta if target_delta is not None and abs(target_delta) >= 0.05 else None,
        })
        row["image_gain_status"] = "IDENTIFIABLE" if row["pre_mae"] > 1e-12 else "PRE_ALREADY_EQUALS_TARGET"
        row["contrast_status"] = "EMPTY_SHELL" if target_delta is None else "BELOW_TARGET_CONTRAST" if abs(target_delta) < 0.05 else "IDENTIFIABLE"
    n_ref, n_pred_vox = int(ref.sum()), int(pred.sum())
    fp = int((pred & ~ref).sum())
    image_mae = _mean(np.abs(image - target), ref)
    pre_mae = _mean(np.abs(pre - target), ref)
    image_gain_identifiable = pre_mae is not None and pre_mae > 1e-12
    distance = ndimage.distance_transform_edt(~ref, sampling=spatial_spacing) if n_ref else None
    shell = support & (ref_labels == 0)
    shell &= (distance >= 2.0 - 1e-9) & (distance <= 4.0 + 1e-9) if distance is not None else False
    target_contrast = float(target[ref].mean() - target[shell].mean()) if n_ref and shell.any() else None
    image_contrast = float(image[ref].mean() - image[shell].mean()) if n_ref and shell.any() else None
    contrast_status = "EMPTY_REFERENCE" if not n_ref else "EMPTY_SHELL" if not shell.any() else (
        "BELOW_TARGET_CONTRAST" if abs(target_contrast) < 0.05 else "IDENTIFIABLE"
    )
    identifiable = contrast_status == "IDENTIFIABLE"
    fraction = image_contrast / target_contrast if identifiable else None
    sign_agrees = bool(image_contrast * target_contrast > 0) if identifiable else None
    per_class = {}
    for class_id in range(4):
        p, r = (pred_labels == class_id) & support, (ref_labels == class_id) & support
        per_class[str(class_id)] = {
            "dice": _dice(p, r), "target_voxels": int(r.sum()), "predicted_voxels": int(p.sum()),
            "target_volume_ml": int(r.sum()) * voxel_ml, "predicted_volume_ml": int(p.sum()) * voxel_ml,
            "false_positive_voxels": int((p & ~r).sum()),
            "reference_status": "NONEMPTY" if r.any() else "EMPTY_REFERENCE",
        }
    return {
        "metric_version": "joint-pixel-capacity-v1", "spacing_mm_zyx": list(spatial_spacing),
        "valid_voxels": int(support.sum()), "target_id3_voxels": n_ref,
        "predicted_id3_voxels": n_pred_vox,
        "id3_dice": _dice(pred, ref) if n_ref else None,
        "id3_dice_status": "NONEMPTY_REFERENCE" if n_ref else "EMPTY_REFERENCE",
        "id3_fp_voxels": fp, "id3_fp_volume_ml": fp * voxel_ml,
        "id3_component_count": len(components), "id3_full_component_count": len(full),
        "id3_full_small_component_count": len(selected), "id3_predicted_component_count": n_pred,
        "id3_component_recall": sum(row["overlap_recall"] >= 0.5 for row in full) / len(full) if full else None,
        "id3_component_precision": n_pred_overlap / n_pred if n_pred else None,
        "id3_component_recall_definition": "fraction of complete reference components with >=0.5 voxel recall",
        "id3_component_precision_definition": "fraction of predicted components overlapping any reference; not one-to-one lesion matching",
        "id3_full_small_component_min_overlap_recall": min(row["overlap_recall"] for row in selected) if selected else None,
        "small_component_definition": f"both Y/X voxel-extent bbox spans strictly <{small_component_max_mm:g} mm",
        "components": components, "per_class": per_class,
        "image_id3_mae": image_mae, "pre_id3_mae": pre_mae,
        "image_non_id3_mae": _mean(np.abs(image - target), support & ~ref),
        "pre_non_id3_mae": _mean(np.abs(pre - target), support & ~ref),
        "image_improves_pre_id3": bool(image_mae < pre_mae) if image_gain_identifiable else None,
        "image_gain_status": "IDENTIFIABLE" if image_gain_identifiable else "EMPTY_REFERENCE" if not n_ref else "PRE_ALREADY_EQUALS_TARGET",
        "shell_voxels": int(shell.sum()), "target_id3_shell_contrast": target_contrast,
        "image_id3_shell_contrast": image_contrast, "pre_id3_shell_contrast": float(pre[ref].mean() - pre[shell].mean()) if n_ref and shell.any() else None,
        "contrast_identifiable": identifiable, "contrast_status": contrast_status,
        "contrast_sign_agrees": sign_agrees, "contrast_fraction": fraction,
        "contrast_agrees_50pct": bool(sign_agrees and fraction >= 0.5) if identifiable else None,
        "unsupported_id1_voxels": int(((pred_labels == 1) & support).sum()),
        "predicted_nonzero_outside_valid_voxels": int(((pred_labels != 0) & ~support).sum()),
        "image_valid_min": float(image[support].min()), "image_valid_max": float(image[support].max()),
        "image_valid_std": float(image[support].std()),
        "generated_id3_mean": _mean(image, pred),
        "reference_id3_mean": _mean(image, ref),
    }


def evaluate_capacity(
    results: Sequence[Mapping[str, Any]], gates: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Apply frozen engineering gates to P1/N1 x seeds 11,22,33.

    Rows are {alias, seed, **score_pair(...)}. Every required row must exist
    exactly once. A seed is a replicate of a TRAIN condition, not a patient.
    Image and label gates must pass in the SAME positive seeds. Missing or
    duplicate rows return INCOMPLETE; unidentifiable image evidence never passes.
    """
    limits = dict(_DEFAULT_GATES)
    if gates:
        unknown = set(gates) - set(limits)
        if unknown:
            raise ValueError(f"unknown capacity gates: {sorted(unknown)}")
        limits.update(gates)
    for name, value in limits.items():
        if name == "require_small_component_image_evidence":
            if not isinstance(value, bool):
                raise ValueError("require_small_component_image_evidence must be boolean")
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid gate {name}")
    if not 1 <= limits["passing_seeds_min"] <= 3 or int(limits["passing_seeds_min"]) != limits["passing_seeds_min"]:
        raise ValueError("passing_seeds_min must be an integer from 1 through 3")
    expected = {(alias, seed) for alias in ("P1", "N1") for seed in (11, 22, 33)}
    keyed: dict[tuple[str, int], Mapping[str, Any]] = {}
    duplicates = []
    unexpected = []
    for row in results:
        key = (row.get("alias"), row.get("seed"))
        if key not in expected:
            unexpected.append(list(key))
        elif key in keyed:
            duplicates.append(list(key))
        else:
            keyed[key] = row
    missing = sorted(expected - set(keyed))
    base = {
        "expected_outputs": 6, "received_rows": len(results), "unique_required_outputs": len(keyed),
        "missing": [list(key) for key in missing], "duplicate_rows": duplicates,
        "unexpected_rows": unexpected, "gates": limits,
        "scope": "two TRAIN patches; capacity only; no generalization or clinical inference",
    }
    if missing or duplicates or unexpected:
        return {**base, "status": "INCOMPLETE", "fit_capacity_only": False}
    positive_rows = []
    negative_rows = []
    for seed in (11, 22, 33):
        p = keyed[("P1", seed)]
        n = keyed[("N1", seed)]
        if p["target_id3_voxels"] <= 0 or n["target_id3_voxels"] != 0:
            raise ValueError("P1 must have reference ID3 and N1 must have no reference ID3")
        component_values = [row["overlap_recall"] for row in p["components"] if row["selected_small_complete"]]
        component_ok = bool(component_values) and min(component_values) >= limits["component_recall_min"]
        label_ok = p["id3_dice"] is not None and p["id3_dice"] >= limits["positive_id3_dice_min"] and component_ok
        tc, ic = p["target_id3_shell_contrast"], p["image_id3_shell_contrast"]
        contrast_identifiable = tc is not None and abs(tc) >= limits["contrast_min_abs"]
        image_identifiable = contrast_identifiable and p["image_gain_status"] == "IDENTIFIABLE"
        contrast_ok = bool(contrast_identifiable and ic is not None and tc * ic > 0 and abs(ic) >= limits["contrast_fraction_min"] * abs(tc))
        small_image_rows = []
        for component in p["components"]:
            if not component["selected_small_complete"]:
                continue
            ct, ci = component["target_shell_contrast"], component["image_shell_contrast"]
            component_identifiable = ct is not None and abs(ct) >= limits["contrast_min_abs"] and component["pre_mae"] > 1e-12
            component_contrast_ok = bool(component_identifiable and ci is not None and ct * ci > 0
                                         and abs(ci) >= limits["contrast_fraction_min"] * abs(ct))
            small_image_rows.append({
                "component_id": component["component_id"], "identifiable": bool(component_identifiable),
                "improves_pre": component["image_mae"] < component["pre_mae"] if component["pre_mae"] > 1e-12 else None,
                "contrast_pass": component_contrast_ok,
                "image_pass": bool(component_identifiable and component["image_mae"] < component["pre_mae"] and component_contrast_ok),
            })
        small_identifiable = bool(small_image_rows) and all(row["identifiable"] for row in small_image_rows)
        small_image_ok = bool(small_image_rows) and all(row["image_pass"] for row in small_image_rows)
        if limits["require_small_component_image_evidence"]:
            image_identifiable = image_identifiable and small_identifiable
        image_ok = image_identifiable and p["image_improves_pre_id3"] is True and contrast_ok
        if limits["require_small_component_image_evidence"]:
            image_ok = image_ok and small_image_ok
        positive_rows.append({
            "seed": seed, "label_pass": bool(label_ok), "component_pass": component_ok,
            "small_component_eligible": bool(component_values),
            "image_identifiable": bool(image_identifiable), "contrast_pass": contrast_ok,
            "small_component_image_identifiable": small_identifiable,
            "small_component_image_pass": small_image_ok,
            "small_component_image_details": small_image_rows,
            "image_pass": bool(image_ok), "joint_pass": bool(label_ok and image_ok),
        })
        negative_rows.append({"seed": seed, "pass": n["id3_fp_voxels"] <= limits["negative_id3_voxels_max"], "id3_fp_voxels": n["id3_fp_voxels"]})
    needed = limits["passing_seeds_min"]
    label_count = sum(row["label_pass"] for row in positive_rows)
    image_count = sum(row["image_pass"] for row in positive_rows)
    joint_count = sum(row["joint_pass"] for row in positive_rows)
    negative_count = sum(row["pass"] for row in negative_rows)
    eligible = all(row["small_component_eligible"] and row["image_identifiable"] for row in positive_rows)
    passed = joint_count >= needed and negative_count >= needed
    label_passed = label_count >= needed and negative_count >= needed
    status = "FIT_CAPACITY_ONLY" if passed else "INCONCLUSIVE" if not eligible else "ITERATE"
    evidence = "JOINT_CAPACITY" if passed else "LABEL_ONLY_CAPACITY" if label_passed else "PARTIAL_OR_NO_CAPACITY"
    return {
        **base, "status": status, "evidence_status": evidence, "fit_capacity_only": passed,
        "positive_label_passing_seeds": label_count, "positive_image_passing_seeds": image_count,
        "positive_joint_passing_seeds": joint_count, "negative_passing_seeds": negative_count,
        "positive_seed_details": positive_rows, "negative_seed_details": negative_rows,
    }
