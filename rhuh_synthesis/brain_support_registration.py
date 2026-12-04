"""Same-visit native-to-distributed alignment with an independent fixed ROI.

Matrices are direct fixed/distributed RAS -> moving/native RAS pull maps.
Normal-anatomy labels and projected moving brain masks never define the ROI.
MI is engineering evidence only; every output still needs anatomical review.
"""

import time

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from scripts.native_alignment_sensitivity import (
    affine_transform,
    optimize,
    perturbations,
)

from .brain_shift_native import _unit_scale, head_support, native_reference
from .geometry import resample_to_frame, sitk_image
from .native_pilot_registration import _mask, _metric, validate_rigid


def _image(image, *, allow_constant=False):
    if not isinstance(image, nib.spatialimages.SpatialImage) or len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError("A finite three-dimensional NIfTI is required")
    affine = np.asarray(image.affine, float)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if (not np.isfinite(affine).all() or np.any(spacing <= 0)
            or not np.allclose(affine[3], (0, 0, 0, 1))
            or not np.allclose((affine[:3, :3] / spacing).T @ (affine[:3, :3] / spacing), np.eye(3), atol=1e-5)):
        raise ValueError("Finite invertible orthogonal MRI geometry is required; shear is unsupported")
    if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("MRI spatial units must be millimetres")
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all() or (not allow_constant and np.ptp(values) <= 0):
        raise ValueError("MRI must be finite and nonconstant")
    return values, spacing


def _settings(settings):
    cfg = dict(settings.get("native_alignment", settings))
    for key in ("fit_spacing_mm", "checkerboard_block_mm", "rigid_budget_seconds", "affine_budget_seconds"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ("brain_erosion_mm", "pathology_exclusion_mm"):
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be nonnegative and finite")
    bounds = np.asarray(cfg["affine_singular_bounds"], float)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or not 0 < bounds[0] <= 1 <= bounds[1]
            or cfg["minimum_fit_voxels"] < 1 or int(cfg["minimum_fit_voxels"]) != cfg["minimum_fit_voxels"]
            or cfg["threads"] < 1 or int(cfg["threads"]) != cfg["threads"]
            or cfg["rigid_rotation_starts_deg"] != [-3., 3.]):
        raise ValueError("Invalid bounds/counts or unsupported rigid starts (requires -3/+3 degrees)")
    return cfg


def _same_grid(array, shape, *, labels=False):
    values = np.asarray(array)
    allowed = (0, 1, 2, 3) if labels else (0, 1)
    if values.shape != shape or not np.isfinite(values).all() or not np.isin(values, allowed).all():
        raise ValueError("Support/pathology must have the original fixed XYZ grid and valid integer IDs")
    return values > 0


def prepare_fit_inputs(fixed, moving, brain_support_xyz, pathology_xyz, settings):
    """Build source-support ROI and independent 32-mm spatial blocks.

    Source-grid physical distance maps are sampled onto the fit grid before
    thresholding, so a tiny pathology label cannot vanish during downsampling.
    Binary support is sampled nearest; no registration enters mask construction.
    Unknown NIfTI units are reported, with the caller supplying RAS-mm affines.
    """
    cfg = _settings(settings)
    fv, spacing = _image(fixed)
    mv, _ = _image(moving)
    support = _same_grid(brain_support_xyz, fixed.shape)
    lesion = _same_grid(pathology_xyz, fixed.shape, labels=True)
    if not support.any():
        raise ValueError("Fixed brain support is empty")
    reference, affine = native_reference(fixed, cfg["fit_spacing_mm"])
    moving_reference, _ = native_reference(moving, cfg["fit_spacing_mm"])

    def resample(values, source, target, order=1):
        return sitk.Resample(sitk_image(values, source.affine), target, sitk.Transform(3, sitk.sitkIdentity),
                             sitk.sitkLinear if order else sitk.sitkNearestNeighbor, 0.)

    fixed_fit = resample(fv, fixed, reference)
    moving_fit = resample(mv, moving, moving_reference)
    brain = sitk.GetArrayFromImage(resample(support.astype(np.uint8), fixed, reference, 0)) > 0
    valid = sitk.GetArrayFromImage(resample(np.ones(fixed.shape, np.float32), fixed, reference)) > .999
    brain &= valid
    # Padding defines the external boundary even when source support touches FOV.
    interior = ndimage.distance_transform_edt(np.pad(support, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    distance = sitk.GetArrayFromImage(resample(interior.astype(np.float32), fixed, reference))
    far = brain & (distance > cfg["brain_erosion_mm"])
    if lesion.any():
        distance = ndimage.distance_transform_edt(~lesion, sampling=spacing)
        far &= sitk.GetArrayFromImage(resample(distance.astype(np.float32), fixed, reference)) > cfg["pathology_exclusion_mm"]
    xyz = np.moveaxis(np.indices(far.shape, dtype=float)[::-1], 0, -1)
    world = xyz @ affine[:3, :3].T + affine[:3, 3]
    parity = np.floor(world / cfg["checkerboard_block_mm"]).sum(axis=-1).astype(np.int64) % 2 == 0
    fit, heldout = far & parity, far & ~parity
    minimum = cfg["minimum_fit_voxels"]
    if min(fit.sum(), heldout.sum()) < minimum:
        raise ValueError(f"Fit/heldout source-support ROI has fewer than {minimum} voxels")
    moving_head = head_support(moving_fit)
    masks = {"fit": _mask(fit, reference), "heldout": _mask(heldout, reference), "moving": moving_head,
             "brain": brain, "far": far, "fixed_affine": affine,
             "centre": world[brain].mean(axis=0),
             "counts": {"fixed_source_brain": int(brain.sum()), "fixed_far": int(far.sum()),
                        "fit": int(fit.sum()), "heldout": int(heldout.sum()),
                        "moving_whole_head_proxy": int(sitk.GetArrayFromImage(moving_head).sum())}}
    return _unit_scale(fixed_fit, _mask(brain, reference)), _unit_scale(moving_fit, moving_head), masks


def _matrix_qc(matrix, bounds):
    values = np.asarray(matrix, float)
    if (values.shape != (4, 4) or not np.isfinite(values).all()
            or not np.allclose(values[3], (0, 0, 0, 1))):
        raise ValueError("Matrix must be finite homogeneous 4x4")
    determinant = float(np.linalg.det(values[:3, :3]))
    if determinant <= 0:
        raise ValueError("Matrix must have a positive determinant")
    inverse = np.linalg.inv(values)
    if not np.isfinite(inverse).all():
        raise ValueError("Matrix inverse is nonfinite")
    scales = np.linalg.svd(values[:3, :3], compute_uv=False)
    allowed = bool(np.all(scales >= bounds[0]) and np.all(scales <= bounds[1]))
    return {"matrix_ras": values.tolist(), "inverse_matrix_ras": inverse.tolist(), "determinant": determinant,
            "singular_values": scales.tolist(), "within_affine_bounds": allowed}


def _fit_score(matrix, fixed, moving, masks):
    return _metric(fixed, moving, masks["fit"], masks["moving"], affine_transform(matrix))


def _arm(matrix, fixed, moving, masks, cfg, score):
    result = _matrix_qc(matrix, cfg["affine_singular_bounds"])
    result.update(fit_negative_MI=score, heldout_negative_MI=_metric(
        fixed, moving, masks["heldout"], masks["moving"], affine_transform(matrix)),
        status="REVIEW_REQUIRED" if score is not None else "UNDEFINED_FIT_METRIC",
        final_source_grid_coverage="NOT_RUN_USE_SINGLE_PASS_EXPORT")
    return result


def fit_native_to_reference(fixed_distributed_nib, moving_native_nib, brain_support_XYZ, pathology_XYZ,
                            initial_pull_RAS, settings, seed):
    """Compare original, fit-selected rigid and exploratory bounded affine.

    Selection minimizes full fit-mask negative MI only. Ties retain original.
    Heldout MI is evaluated after selection and cannot select a rigid start.
    Optimizer failures/budget exhaustion remain explicit attempts, never zeros.
    """
    cfg = _settings(settings)
    original = validate_rigid(initial_pull_RAS)
    began = time.perf_counter()
    attempts, candidates = [], []
    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg["threads"]))
    try:
        fixed, moving, masks = prepare_fit_inputs(fixed_distributed_nib, moving_native_nib,
                                                 brain_support_XYZ, pathology_XYZ, cfg)
        original_score = _fit_score(original, fixed, moving, masks)
        if original_score is not None and np.isfinite(original_score):
            candidates.append((original_score, "original_unfitted", original))
        deadline = time.perf_counter() + cfg["rigid_budget_seconds"]
        for name, initial in perturbations(original, masks["centre"]):
            if time.perf_counter() >= deadline:
                attempts.append({"start": name, "status": "NOT_ATTEMPTED_BUDGET"})
                continue
            started = time.perf_counter()
            try:
                fitted, _, stop = optimize(fixed, moving, masks, initial, False, deadline, int(seed))
                hit_deadline = time.perf_counter() >= deadline
                fitted = validate_rigid(fitted)
                score = _fit_score(fitted, fixed, moving, masks)
                if score is None or not np.isfinite(score):
                    raise ValueError("Undefined fit MI")
                attempts.append({"start": name, "status": "BUDGET_STOP" if hit_deadline else "OK",
                                 "hit_deadline": hit_deadline, "fit_negative_MI": score,
                                 "matrix_ras": fitted.tolist(), "stop": stop,
                                 "seconds": time.perf_counter() - started})
                candidates.append((score, name, fitted))
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                attempts.append({"start": name, "status": "FAILED", "reason": str(exc),
                                 "seconds": time.perf_counter() - started})
        arms = {"original": _arm(original, fixed, moving, masks, cfg, original_score)}
        if not candidates:
            arms.update(rigid={"status": "NO_VALID_FIT_CANDIDATE"}, affine={"status": "NOT_RUN_NO_VALID_RIGID"})
        else:
            score, selected, best = min(candidates, key=lambda item: item[0])
            arms["rigid"] = _arm(best, fixed, moving, masks, cfg, score)
            arms["rigid"]["selected_start"] = selected
            arms["rigid"]["selected_attempt_status"] = next(
                (row["status"] for row in attempts if row["start"] == selected), "UNFITTED_BASELINE")
            arms["rigid"]["status"] = "ORIGINAL_RETAINED" if selected == "original_unfitted" else "REVIEW_REQUIRED"
            started = time.perf_counter()
            try:
                candidate, _, stop = optimize(fixed, moving, masks, best, True,
                    started + cfg["affine_budget_seconds"], int(seed))
                hit_deadline = time.perf_counter() >= started + cfg["affine_budget_seconds"]
                qc = _matrix_qc(candidate, cfg["affine_singular_bounds"])
                if qc["within_affine_bounds"]:
                    affine_score = _fit_score(candidate, fixed, moving, masks)
                    if affine_score is None or not np.isfinite(affine_score):
                        raise ValueError("Undefined affine fit MI")
                    arms["affine"] = _arm(candidate, fixed, moving, masks, cfg, affine_score)
                    arms["affine"]["status"] = "BUDGET_STOP" if hit_deadline else "EXPLORATORY_REVIEW_REQUIRED"
                else:
                    arms["affine"] = dict(qc, status="REJECTED_AFFINE_BOUNDS")
                arms["affine"].update(stop=stop, hit_deadline=hit_deadline, candidate_role="EXPLORATORY_AFFINE",
                                       seconds=time.perf_counter() - started)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                arms["affine"] = {"status": "FAILED", "reason": str(exc), "seconds": time.perf_counter() - started}
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    return {"status": "SAME_VISIT_ALIGNMENT_REVIEW_REQUIRED", "arms": arms, "rigid_attempts": attempts,
            "mapping": "fixed_distributed_RAS_to_moving_native_RAS_pull",
            "inverse_mapping": "moving_native_RAS_to_fixed_distributed_RAS",
            "selection": "Full fit-mask negative MI only; ties retain original; affine exploratory",
            "mask_counts": masks["counts"], "settings": cfg, "seed": int(seed),
            "spatial_units": {"fixed": fixed_distributed_nib.header.get_xyzt_units()[0],
                              "moving": moving_native_nib.header.get_xyzt_units()[0],
                              "contract": "Input affine physical coordinates must be RAS millimetres"},
            "seconds": time.perf_counter() - began,
            "limitations": ["Moving support is an Otsu whole-head proxy, not a brain mask",
                            "Known pathology exclusion does not guarantee healthy remaining tissue",
                            "MI and source FOV do not establish label correspondence or clinical alignment"]}


def sample_native_to_reference(moving_native_nib, fixed_reference_nib, pull_RAS, *, labels=False, fill=0.):
    """Sample original native XYZ voxels once onto the fixed original grid.

    Intensity: linear. Integer labels: nearest, with original IDs preserved.
    FOV: linear sampling of source ones > .999; this is not a brain mask.
    """
    values, _ = _image(moving_native_nib, allow_constant=labels)
    _image(fixed_reference_nib)
    _matrix_qc(pull_RAS, (0., np.inf))
    if not np.isfinite(fill):
        raise ValueError("Finite sampling fill required")
    if labels:
        original = np.asarray(moving_native_nib.dataobj)
        if not np.equal(original, np.rint(original)).all() or fill != int(fill):
            raise ValueError("Nearest label sampling requires integer IDs/fill")
        values = original
    arguments = (moving_native_nib.affine, fixed_reference_nib.shape, fixed_reference_nib.affine)
    sampled, _ = resample_to_frame(values, *arguments, order=0 if labels else 1, fill=fill, transform=pull_RAS)
    fov, _ = resample_to_frame(np.ones(moving_native_nib.shape, np.float32), *arguments,
                              order=1, fill=0., transform=pull_RAS)
    if not np.isfinite(sampled).all():
        raise ValueError("Sampled output is nonfinite")
    return sampled, fov > .999
