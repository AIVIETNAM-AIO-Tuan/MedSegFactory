"""Structure, edge and distribution readouts of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §6.2).

CPU only. Frame arrays are ZYX on the 1 mm export grid (slabs keep their contiguous Z). Every
metric uses only centres whose whole stencil is valid: missing voxels are never filled with 0 for
an edge or SSIM value, and the >= 500 rule applies after that filtering. No number here is a
clinical rule; NA keeps its reason and is never replaced by 0 or 1.

- ``ssim3d``: SSIM3D_7mm, box 7x7x7, data_range 1, K1 .01, K2 .03, sample covariance, averaged
  over ROI centres whose full window is valid. A frame that is not 1 mm is BLOCKED (no resampling).
- ``gradient_error``: per axis ``E_a = mean_ROI |d_a I - d_a R|`` with central differences divided by
  ``2 x spacing_a`` (normalized intensity / mm), total ``= mean(E_a)`` on one common centre set;
  optional Gaussian sigma (mm) smoothing first, truncate 3 sigma, whole smoothed stencil valid.
"""
import math

import numpy as np
from scipy import ndimage

from . import generator_diagnostics_regions as GR

SSIM3D = {"window": 7, "data_range": 1.0, "k1": 0.01, "k2": 0.03, "covariance": "sample (N-1)"}
MIN_VOXELS = GR.MIN_VOXELS
TRUNCATE = 3.0


def _bbox(mask, margin):
    points = np.argwhere(mask)
    low = np.maximum(points.min(axis=0) - margin, 0)
    high = np.minimum(points.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high))


def isotropic_1mm(spacing):
    return bool(np.allclose(np.asarray(spacing, float), 1.0, rtol=0, atol=1e-6))


def ssim3d(pred, ref, valid, roi, spacing, *, min_voxels=MIN_VOXELS):
    """SSIM3D_7mm of ``pred`` against ``ref`` at ROI centres with a full valid 7x7x7 window."""
    roi = np.asarray(roi, bool)
    row = {"ssim3d": None, "ssim3d_centres": 0, "ssim3d_status": "", "ssim3d_na_reason": ""}
    if not isotropic_1mm(spacing):
        return dict(row, ssim3d_status="BLOCKED", ssim3d_na_reason="frame_not_1mm_no_implicit_resampling")
    if not roi.any():
        return dict(row, ssim3d_status="NA", ssim3d_na_reason="empty_roi")
    radius = SSIM3D["window"] // 2
    box = _bbox(roi, radius)
    x = np.asarray(pred, np.float64)[box]
    y = np.asarray(ref, np.float64)[box]
    usable = np.asarray(valid, bool)[box] & np.isfinite(x) & np.isfinite(y)
    cube = np.ones((SSIM3D["window"],) * 3, bool)
    centres = roi[box] & ndimage.binary_erosion(usable, structure=cube, border_value=0)
    n = int(centres.sum())
    row["ssim3d_centres"] = n
    if n < min_voxels:
        return dict(row, ssim3d_status="NA", ssim3d_na_reason=f"full_window_centres_under_{min_voxels}")
    x, y = np.where(usable, x, 0.0), np.where(usable, y, 0.0)
    size = SSIM3D["window"]
    count = float(size ** 3)
    mean = lambda value: ndimage.uniform_filter(value, size=size, mode="constant")
    mx, my = mean(x), mean(y)
    factor = count / (count - 1.0)
    vx = (mean(x * x) - mx * mx) * factor
    vy = (mean(y * y) - my * my) * factor
    cxy = (mean(x * y) - mx * my) * factor
    c1 = (SSIM3D["k1"] * SSIM3D["data_range"]) ** 2
    c2 = (SSIM3D["k2"] * SSIM3D["data_range"]) ** 2
    score = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    value = float(score[centres].mean())
    if not math.isfinite(value):
        return dict(row, ssim3d_status="NA", ssim3d_na_reason="nonfinite_score")
    return dict(row, ssim3d=value, ssim3d_status="FULL")


def _stencil(axes, sigma_vox):
    """Exact footprint: the Gaussian box (radius per axis) dilated by the +-1 central-difference cross."""
    radius = [int(TRUNCATE * s + .5) if s > 0 else 0 for s in sigma_vox]
    reach = [r + (1 if axis in axes else 0) for axis, r in enumerate(radius)]
    footprint = np.zeros([2 * r + 1 for r in reach], bool)
    centre = tuple(reach)
    box = tuple(slice(c - r, c + r + 1) for c, r in zip(centre, radius))
    footprint[box] = True
    out = footprint.copy()
    for axis in axes:
        out |= np.roll(footprint, 1, axis=axis) | np.roll(footprint, -1, axis=axis)
    return out, reach


def gradient_error(pred, ref, valid, roi, spacing, *, axes=(0, 1, 2), sigma_mm=None, min_voxels=MIN_VOXELS,
                   prefix="grad"):
    """Mean |central-difference gradient difference| per axis on one common valid-stencil centre set."""
    roi = np.asarray(roi, bool)
    spacing = np.asarray(spacing, float)
    names = {0: "z", 1: "y", 2: "x"}
    row = {f"{prefix}_err_{names[a]}": None for a in axes}
    row.update({f"{prefix}_err_total": None, f"{prefix}_centres": 0, f"{prefix}_status": "",
                f"{prefix}_na_reason": "",
                f"{prefix}_rule": ("central difference / (2 spacing_mm); common centres with a valid stencil"
                                   + (f"; Gaussian sigma {sigma_mm} mm, truncate 3 sigma, full stencil valid"
                                      if sigma_mm else ""))})
    if not roi.any():
        return dict(row, **{f"{prefix}_status": "NA", f"{prefix}_na_reason": "empty_roi"})
    sigma_vox = ([float(sigma_mm) / s if axis in axes else 0.0 for axis, s in enumerate(spacing)]
                 if sigma_mm else [0.0] * roi.ndim)
    footprint, reach = _stencil(axes, sigma_vox)
    box = _bbox(roi, max(reach) + 1)
    x = np.asarray(pred, np.float64)[box]
    y = np.asarray(ref, np.float64)[box]
    usable = np.asarray(valid, bool)[box] & np.isfinite(x) & np.isfinite(y)
    centres = roi[box] & ndimage.binary_erosion(usable, structure=footprint, border_value=0)
    n = int(centres.sum())
    row[f"{prefix}_centres"] = n
    if n < min_voxels:
        return dict(row, **{f"{prefix}_status": "NA", f"{prefix}_na_reason": f"valid_stencil_centres_under_{min_voxels}"})
    x, y = np.where(usable, x, 0.0), np.where(usable, y, 0.0)
    if sigma_mm:
        x = ndimage.gaussian_filter(x, sigma=sigma_vox, truncate=TRUNCATE, mode="constant")
        y = ndimage.gaussian_filter(y, sigma=sigma_vox, truncate=TRUNCATE, mode="constant")
    values = []
    for axis in axes:
        forward, backward = [slice(None)] * roi.ndim, [slice(None)] * roi.ndim
        dx = np.zeros_like(x)
        dy = np.zeros_like(y)
        inner = [slice(None)] * roi.ndim
        inner[axis] = slice(1, -1)
        forward[axis], backward[axis] = slice(2, None), slice(None, -2)
        dx[tuple(inner)] = (x[tuple(forward)] - x[tuple(backward)]) / (2 * spacing[axis])
        dy[tuple(inner)] = (y[tuple(forward)] - y[tuple(backward)]) / (2 * spacing[axis])
        value = float(np.abs(dx - dy)[centres].mean())
        row[f"{prefix}_err_{names[axis]}"] = value
        values.append(value)
    row[f"{prefix}_err_total"] = float(np.mean(values))
    row[f"{prefix}_status"] = "FULL"
    return row


def intensity(image, roi, prefix="int"):
    """Finite-value distribution in a fixed ROI (``GR.intensity``) plus the non-finite count."""
    roi = np.asarray(roi, bool)
    values = np.asarray(image, np.float64)[roi]
    summary = GR.intensity(image, roi)
    summary["nonfinite"] = int((~np.isfinite(values)).sum())
    return {f"{prefix}_{key}": value for key, value in summary.items()}


def readout(pred, ref, valid, rois, levels, spacing, *, full=(), texture=True, **context):
    """One row per ROI: MAE and axial SSIM (r1 reader) and, for ROIs in ``full``, SSIM3D,
    gradient error (plain and Gaussian 1 mm) and the prediction's intensity distribution."""
    comparison = GR.Comparison(pred, ref, valid, levels, texture=texture)
    rows = []
    usable = comparison.usable
    for name, roi in rois.items():
        row = dict(context, region=name, **comparison.read(roi))
        if name in full:
            row.update(ssim3d(pred, ref, valid, roi, spacing))
            row.update(gradient_error(pred, ref, valid, roi, spacing))
            row.update(gradient_error(pred, ref, valid, roi, spacing, sigma_mm=1.0, prefix="grad_s1"))
            row.update(intensity(pred, roi & usable))
        rows.append(row)
    return rows


def slice_readout(pred, ref, valid, rois, spacing_yx, **context):
    """P1 in-plane readout on stacked, non-contiguous slices ``[N,H,W]``: MAE and y/x gradient error only."""
    rows = []
    spacing = (1.0, *spacing_yx)
    usable = np.asarray(valid, bool) & np.isfinite(pred) & np.isfinite(ref)
    for name, roi in rois.items():
        measured = np.asarray(roi, bool) & usable
        n = int(measured.sum())
        row = dict(context, region=name, roi_voxels=int(np.asarray(roi, bool).sum()), measured_voxels=n,
                   mae=float(np.abs(np.asarray(pred, np.float64) - ref)[measured].mean()) if n >= MIN_VOXELS else None,
                   mae_na_reason="" if n >= MIN_VOXELS else f"measured_under_{MIN_VOXELS}")
        row.update(gradient_error(pred, ref, valid, roi, spacing, axes=(1, 2), prefix="grad_yx"))
        rows.append(row)
    return rows
