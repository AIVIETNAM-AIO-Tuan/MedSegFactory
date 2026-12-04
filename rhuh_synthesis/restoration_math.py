"""Numerical operators and image metrics for EXP-2026-014-A1-RAM2.

Volumes use ZYX order. Blur is discrete circular convolution along Z with a
Gaussian truncated at ceil(4 sigma / spacing) on each side. Padding belongs to
the caller and must be shared by observations and all reconstruction methods.
"""

import math

import numpy as np
from scipy import ndimage

from .evaluation import physical_dilation


def _volume(array, name):
    array = np.asarray(array)
    if array.ndim != 3 or array.size == 0 or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a nonempty real ZYX volume")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")
    return array.astype(np.float64, copy=False)


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def gaussian_kernel(sigma_mm, spacing_mm):
    """Return a normalized odd 1D kernel, with a delta at sigma zero."""
    spacing = _positive(spacing_mm, "spacing_mm")
    sigma = float(sigma_mm)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma_mm must be finite and nonnegative")
    radius = math.ceil(4.0 * sigma / spacing)
    if radius == 0:
        return np.ones(1, dtype=np.float64)
    positions = np.arange(-radius, radius + 1, dtype=np.float64) * spacing
    weights = np.exp(-0.5 * (positions / sigma) ** 2)
    return weights / weights.sum()


def gaussian_otf(length, sigma_mm, spacing_mm=1.0):
    """Return the full FFT of the discrete kernel with its centre at index zero."""
    if not isinstance(length, (int, np.integer)) or isinstance(length, bool) or length < 1:
        raise ValueError("length must be a positive integer")
    weights = gaussian_kernel(sigma_mm, spacing_mm)
    offsets = np.arange(len(weights)) - len(weights) // 2
    kernel = np.zeros(int(length), dtype=np.float64)
    np.add.at(kernel, offsets % length, weights)
    return np.fft.fft(kernel)


def blur_z(volume_zyx, sigma_mm, spacing_z_mm=1.0):
    """Apply the common circular Gaussian forward operator to a ZYX volume."""
    image = _volume(volume_zyx, "volume_zyx")
    transfer = gaussian_otf(image.shape[0], sigma_mm, spacing_z_mm)[:, None, None]
    return np.fft.ifft(np.fft.fft(image, axis=0) * transfer, axis=0).real.astype(np.float32)


def tikhonov_z(observation, sigma_mm, regularization, spacing_z_mm=1.0):
    """Solve min ||A x-y||² + regularization ||x||² by the exact Fourier formula."""
    image = _volume(observation, "observation")
    strength = _positive(regularization, "regularization")
    transfer = gaussian_otf(image.shape[0], sigma_mm, spacing_z_mm)[:, None, None]
    inverse = transfer.conjugate() / (np.abs(transfer) ** 2 + strength)
    return np.fft.ifft(np.fft.fft(image, axis=0) * inverse, axis=0).real.astype(np.float32)


def normalize_image(image):
    """Return float32 unit data and an invertible offset/scale without clipping."""
    image = _volume(image, "image")
    offset = float(image.min())
    scale = float(image.max() - offset)
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("image must have a finite nonzero dynamic range")
    return ((image - offset) / scale).astype(np.float32), {"offset": offset, "scale": scale}


def _roi_mae(error, roi):
    return float(error[roi].mean()) if roi.any() else None


def _ssim_3d(reference, prediction, brain):
    # A separable minimum filter is exactly a full-cube erosion and avoids
    # materializing or iterating over a 343-element structuring footprint.
    valid = ndimage.minimum_filter(brain, size=7, mode="constant", cval=0)
    count = int(valid.sum())
    if not count:
        return None, 0, "no_complete_brain_window"
    mean_ref = ndimage.uniform_filter(reference, size=7)
    mean_pred = ndimage.uniform_filter(prediction, size=7)
    variance_ref = ndimage.uniform_filter(reference * reference, size=7) - mean_ref**2
    variance_pred = ndimage.uniform_filter(prediction * prediction, size=7) - mean_pred**2
    covariance = ndimage.uniform_filter(reference * prediction, size=7) - mean_ref * mean_pred
    numerator = (2 * mean_ref * mean_pred + 0.01**2) * (2 * covariance + 0.03**2)
    denominator = (mean_ref**2 + mean_pred**2 + 0.01**2) * (variance_ref + variance_pred + 0.03**2)
    values = numerator[valid] / denominator[valid]
    if not np.isfinite(values).all():
        raise ValueError("SSIM calculation produced nonfinite values")
    return float(values.mean()), count, ""


def _gradient_errors(reference, prediction, brain, spacing):
    errors, counts = {}, {}
    for axis, name in enumerate(("z", "y", "x")):
        low, middle, high = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
        low[axis], middle[axis], high[axis] = slice(None, -2), slice(1, -1), slice(2, None)
        low, middle, high = tuple(low), tuple(middle), tuple(high)
        valid = brain[low] & brain[middle] & brain[high]
        delta = ((prediction[high] - prediction[low]) - (reference[high] - reference[low])) / (2 * spacing[axis])
        errors[name] = _roi_mae(np.abs(delta), valid)
        counts[name] = int(valid.sum())
    return errors, counts


def score_restoration(reference, prediction, brain, labels, spacing_zyx):
    """Score a restored image against its clean reference on frozen source ROIs.

    PSNR uses data range one. SSIM is 3D uniform-window population covariance.
    An exact reconstruction has mse=0 and psnr=None, reason ``zero_mse`` so the
    record remains strict JSON. Image values are never clipped or re-windowed.
    """
    reference, prediction = _volume(reference, "reference"), _volume(prediction, "prediction")
    brain, labels = np.asarray(brain), np.asarray(labels)
    if not (reference.shape == prediction.shape == brain.shape == labels.shape):
        raise ValueError("reference, prediction, brain and labels must share a grid")
    if brain.dtype != np.bool_:
        if not np.issubdtype(brain.dtype, np.integer) or not np.isin(brain, (0, 1)).all():
            raise ValueError("brain must be boolean or a zero/one integer mask")
        brain = brain.astype(bool)
    if not brain.any():
        raise ValueError("brain ROI is empty")
    if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError("labels must contain integer IDs 0, 1, 2 or 3")
    spacing = np.asarray(spacing_zyx, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("spacing_zyx must hold three positive finite millimetre values")

    error = np.abs(prediction - reference)
    mse = float(np.mean(error[brain] ** 2))
    ssim, ssim_voxels, ssim_reason = _ssim_3d(reference, prediction, brain)
    ret = labels == 3
    ret_brain = ret & brain
    ret_roi = physical_dilation(ret, spacing, 1.0) & brain
    ret_roi_count = int(ret_roi.sum())
    ret_roi_reason = "empty_ret" if not ret.any() else "ret_roi_below_20_voxels" if ret_roi_count < 20 else ""
    ring = (physical_dilation(ret, spacing, 5.0) & ~physical_dilation(ret, spacing, 2.0)
            & brain & (labels == 0))
    ring_count = int(ring.sum())
    contrast_reason = "empty_ret" if not ret_brain.any() else "ret_ring_below_50_voxels" if ring_count < 50 else ""
    contrast = contrast_reference = None
    if not contrast_reason:
        contrast = float(prediction[ret_brain].mean() - prediction[ring].mean())
        contrast_reference = float(reference[ret_brain].mean() - reference[ring].mean())
    gradients, gradient_counts = _gradient_errors(reference, prediction, brain, spacing)
    return {
        "brain_voxels": int(brain.sum()), "mse": mse,
        "psnr": -10 * math.log10(mse) if mse > 0 else None,
        "psnr_reason": "" if mse > 0 else "zero_mse", "mae": _roi_mae(error, brain),
        "ssim": ssim, "ssim_voxels": ssim_voxels, "ssim_reason": ssim_reason,
        "ret_roi_mae": _roi_mae(error, ret_roi) if not ret_roi_reason else None,
        "ret_roi_voxels": ret_roi_count, "ret_roi_reason": ret_roi_reason,
        "ret_mae": _roi_mae(error, ret_brain), "ret_voxels": int(ret_brain.sum()),
        "ret_border_mae": _roi_mae(error, ret_roi & ~ret),
        "ret_border_voxels": int((ret_roi & ~ret).sum()),
        "ret_label_voxels": int(ret.sum()), "ret_outside_brain_voxels": int((ret & ~brain).sum()),
        "id2_mae": _roi_mae(error, (labels == 2) & brain), "id2_voxels": int(((labels == 2) & brain).sum()),
        "ret_contrast": contrast, "ret_contrast_reference": contrast_reference,
        "ret_contrast_error": abs(contrast - contrast_reference) if contrast is not None else None,
        "ret_ring_voxels": ring_count, "ret_contrast_reason": contrast_reason,
        "gradient_error": gradients, "gradient_voxels": gradient_counts,
        "outside_unit_fraction": float(((prediction < 0) | (prediction > 1)).mean()),
    }
