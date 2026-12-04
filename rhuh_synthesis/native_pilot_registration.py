"""Deterministic rigid alignment for the five-case native MRI pilot.

Returned matrices map fixed-image RAS physical points to moving-image RAS
physical points. They are pull maps for sampling the original moving image.
The 2-mm fitting images never become the final exported intensity source.
"""

import time

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from .brain_shift_native import _unit_scale, head_support, native_reference
from .geometry import RAS_TO_LPS, euler_to_matrix, lps_to_ras_matrix, sitk_image


def validate_rigid(matrix):
    """Require a finite, proper 4x4 rigid physical point mapping."""
    values = np.asarray(matrix, dtype=float)
    if (values.shape != (4, 4) or not np.isfinite(values).all()
            or not np.allclose(values[3], (0, 0, 0, 1), atol=1e-6)
            or not np.allclose(values[:3, :3].T @ values[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(values[:3, :3]), 1., atol=1e-5)):
        raise ValueError("A finite proper rigid 4x4 RAS point matrix is required")
    return values


def rigid_transform(matrix_ras):
    """Convert a rigid RAS physical point matrix to an ITK LPS transform."""
    lps = RAS_TO_LPS @ validate_rigid(matrix_ras) @ RAS_TO_LPS
    transform = sitk.Euler3DTransform()
    transform.SetMatrix(lps[:3, :3].ravel().tolist())
    transform.SetTranslation(lps[:3, 3].tolist())
    return transform


def _checked_source(image):
    if (not isinstance(image, nib.spatialimages.SpatialImage) or len(image.shape) != 3
            or min(image.shape) < 2 or not np.isfinite(image.affine).all()
            or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8):
        raise ValueError("A finite 3D NIfTI with invertible geometry is required")
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all() or np.ptp(values) <= 0:
        raise ValueError("MRI is nonfinite or constant")
    return sitk_image(values, image.affine)


def fit_inputs(image, exclusion=None):
    """Return 2-mm fit image and far-region masks in its original physical frame."""
    original = _checked_source(image)
    reference, affine = native_reference(image, spacing_mm=2.)
    fitted = sitk.Resample(original, reference, sitk.Transform(3, sitk.sitkIdentity),
                           sitk.sitkLinear, 0.)
    head_image = head_support(fitted)
    head = sitk.GetArrayFromImage(head_image).astype(bool)
    far = head.copy()
    if exclusion is not None:
        labels = np.asanyarray(exclusion.dataobj)
        if labels.ndim != 3 or not np.isfinite(labels).all():
            raise ValueError("Exclusion must be a finite 3D NIfTI")
        label_image = sitk_image((labels > 0).astype(np.uint8), exclusion.affine, sitk.sitkUInt8)
        label_image = sitk.Resample(label_image, reference, sitk.Transform(3, sitk.sitkIdentity),
                                   sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        lesion = sitk.GetArrayFromImage(label_image).astype(bool)
        if lesion.any():
            far &= ndimage.distance_transform_edt(~lesion, sampling=(2., 2., 2.)) > 10.
    if far.sum() < 1000 or far.sum() / head.sum() < .05:
        raise ValueError("Fewer than 1000 far voxels or 5% of head proxy remain")
    grid = np.indices(far.shape, dtype=np.float32)
    ras = np.moveaxis(grid[::-1], 0, -1) * 2. + affine[:3, 3]
    parity = (np.floor(ras / 32.).sum(axis=-1).astype(np.int64) % 2) == 0
    fit, heldout = far & parity, far & ~parity
    if fit.sum() < 1000 or heldout.sum() < 1000:
        raise ValueError("Spatial fit/heldout blocks have fewer than 1000 voxels")
    return _unit_scale(fitted, head_image), {"head": head, "far": far, "fit": fit,
                                            "heldout": heldout}, affine


def _mask(array, reference):
    image = sitk.GetImageFromArray(np.asarray(array, np.uint8))
    image.CopyInformation(reference)
    return image


def _metric(fixed, moving, fixed_mask, moving_mask, transform):
    evaluator = sitk.ImageRegistrationMethod()
    evaluator.SetMetricAsMattesMutualInformation(32)
    evaluator.SetMetricFixedMask(fixed_mask)
    evaluator.SetMetricMovingMask(moving_mask)
    evaluator.SetInterpolator(sitk.sitkLinear)
    evaluator.SetInitialTransform(transform)
    try:
        value = float(evaluator.MetricEvaluate(fixed, moving))
    except RuntimeError:
        return None
    return value if np.isfinite(value) else None


def fit_rigid(fixed, moving, *, fixed_exclusion=None, moving_exclusion=None,
              initial_ras=None, budget_seconds=150., seed=20261204):
    """Return a fixed-RAS -> moving-RAS rigid pull matrix and diagnostic report.

    With no exclusion labels, the result is explicitly a bootstrap whole-head
    alignment. Selection uses the fixed fit blocks. Heldout blocks are reserved
    for reporting, never start selection. Moving masks cover all far tissue so
    two scanner-coordinate checkerboards cannot dictate the transformation.
    """
    if not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("A positive finite registration budget is required")
    began = time.perf_counter()
    fixed_fit, fm, _ = fit_inputs(fixed, fixed_exclusion)
    moving_fit, mm, _ = fit_inputs(moving, moving_exclusion)
    fixed_mask = _mask(fm["fit"], fixed_fit)
    moving_mask = _mask(mm["far"], moving_fit)
    heldout_mask = _mask(fm["heldout"], fixed_fit)
    starts = []
    if initial_ras is not None:
        starts.append(("provided", rigid_transform(initial_ras)))
    for name, mode in (("geometry", sitk.CenteredTransformInitializerFilter.GEOMETRY),
                       ("moments", sitk.CenteredTransformInitializerFilter.MOMENTS)):
        starts.append((name, sitk.CenteredTransformInitializer(
            fixed_fit, moving_fit, sitk.Euler3DTransform(), mode)))
    attempts, candidates = [], []
    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        for name, initial in starts:
            if time.perf_counter() - began >= budget_seconds:
                attempts.append({"start": name, "status": "NOT_ATTEMPTED_BUDGET"})
                continue
            method = sitk.ImageRegistrationMethod()
            method.SetMetricAsMattesMutualInformation(32)
            method.SetMetricSamplingStrategy(method.RANDOM)
            method.SetMetricSamplingPercentage(.10, seed=int(seed))
            method.SetMetricFixedMask(fixed_mask)
            method.SetMetricMovingMask(moving_mask)
            method.SetInterpolator(sitk.sitkLinear)
            method.SetShrinkFactorsPerLevel((4, 2, 1))
            method.SetSmoothingSigmasPerLevel((2, 1, 0))
            method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            method.SetOptimizerAsRegularStepGradientDescent(
                learningRate=1., minStep=.005, numberOfIterations=80,
                gradientMagnitudeTolerance=1e-6)
            method.SetOptimizerScalesFromPhysicalShift()
            method.SetInitialTransform(initial, inPlace=False)
            method.AddCommand(sitk.sitkIterationEvent,
                              lambda m=method: m.StopRegistration()
                              if time.perf_counter() - began >= budget_seconds else None)
            started = time.perf_counter()
            try:
                result = method.Execute(fixed_fit, moving_fit)
                value = _metric(fixed_fit, moving_fit, fixed_mask, moving_mask, result)
                if value is None:
                    raise RuntimeError("Nonfinite or undefined full-fit MI")
                if result.GetName() == "CompositeTransform":
                    result = sitk.Euler3DTransform(result.GetBackTransform())
                matrix = validate_rigid(lps_to_ras_matrix(euler_to_matrix(result)))
                attempts.append({"start": name, "status": "OK", "negative_MI_fit": value,
                                 "seconds": time.perf_counter() - started,
                                 "optimizer_stop": method.GetOptimizerStopConditionDescription(),
                                 "matrix_fixed_ras_to_moving_ras": matrix.tolist()})
                candidates.append((value, name, result, matrix))
            except RuntimeError as exc:
                attempts.append({"start": name, "status": "FAILED", "reason": str(exc),
                                 "seconds": time.perf_counter() - started})
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    if not candidates:
        raise RuntimeError("All native rigid starts failed or budget exhausted")
    metric, selected, transform, matrix = min(candidates, key=lambda item: item[0])
    heldout_metric = _metric(fixed_fit, moving_fit, heldout_mask, moving_mask, transform)
    warped_mask = sitk.GetArrayFromImage(sitk.Resample(
        _mask(mm["head"], moving_fit), fixed_fit, transform,
        sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)).astype(bool)
    overlap = 2. * np.count_nonzero(fm["head"] & warped_mask) / (fm["head"].sum() + warped_mask.sum())
    angle = np.degrees(np.arccos(np.clip((np.trace(matrix[:3, :3]) - 1.) / 2., -1., 1.)))
    report = {
        "status": "EXCLUSION_MASKED_RIGID" if fixed_exclusion is not None or moving_exclusion is not None
                  else "BOOTSTRAP_GLOBAL_RIGID",
        "mapping": "fixed_RAS_physical_point_to_moving_RAS_physical_point",
        "matrix_ras": matrix.tolist(), "inverse_matrix_ras": np.linalg.inv(matrix).tolist(),
        "selected_start": selected, "negative_MI_fit": metric, "negative_MI_heldout": heldout_metric,
        "head_proxy_dice": float(overlap), "rotation_angle_deg": float(angle),
        "determinant": float(np.linalg.det(matrix[:3, :3])), "attempts": attempts,
        "masks": {"fixed": {name: int(mask.sum()) for name, mask in fm.items()},
                  "moving": {name: int(mask.sum()) for name, mask in mm.items()}},
        "settings": {"fit_spacing_mm": 2., "exclusion_margin_mm": 10., "block_mm": 32.,
                     "seed": int(seed), "sampling_fraction": .10, "iterations_per_level": 80,
                     "budget_seconds": float(budget_seconds), "minimum_mask_voxels": 1000,
                     "minimum_far_fraction_of_head": .05, "selection": "full fit-mask MI"},
        "seconds": time.perf_counter() - began,
        "limitations": ["Head support is an intensity proxy", "Heldout MI does not prove tissue correspondence",
                        "Mapping is newly estimated; historical native/distributed lineage remains unverified"],
    }
    return matrix, report
