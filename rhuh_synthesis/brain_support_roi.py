"""Existing source support and pathology-excluded ROI on explicit XYZ grids.

Affines and margins use millimetres. These are geometric support proxies, not
healthy-tissue labels, pial surfaces or evidence of material correspondence.
No input is mutated or implicitly resampled; no neural anatomy is required.
"""

import numpy as np
from scipy import ndimage


def _spacing(affine):
    matrix = np.asarray(affine, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], rtol=0, atol=1e-8)):
        raise ValueError("A finite homogeneous XYZ-to-RAS millimetre affine is required")
    spacing = np.linalg.norm(matrix[:3, :3], axis=0)
    if np.any(spacing <= 0):
        raise ValueError("Affine spacing must be positive")
    direction = matrix[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), rtol=0, atol=1e-6):
        raise ValueError("Physical EDT requires orthogonal axes; sheared grids must be resampled explicitly")
    return spacing


def _volume(values, name):
    array = np.asarray(values)
    if array.ndim != 3 or min(array.shape) < 2:
        raise ValueError(name + " must be a nonempty 3D XYZ array with axes of at least two voxels")
    if np.iscomplexobj(array) or (not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_):
        raise ValueError(name + " must be numeric")
    if not np.isfinite(array).all():
        raise ValueError(name + " contains NaN/Inf")
    return array


def _binary(values, name, shape=None):
    array = _volume(values, name)
    if shape is not None and array.shape != shape:
        raise ValueError(name + " shape differs from source geometry")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(name + " must contain only binary values 0/1")
    return array.astype(bool, copy=True)


def derive_brain_support(image, affine, *, supplied_mask=None, mask_affine=None,
                         recorded_background=None, min_border_fraction=.9):
    """Prefer a supplied same-grid mask, otherwise verify recorded background.

    A supplied mask requires its own matching affine. The background path uses
    the established border/whole-volume-mode detector, including signed data.
    Missing or ambiguous background raises; it never falls back to all voxels.
    The returned raw_support is an independent boolean copy, not an envelope.
    """
    values = _volume(image, "MRI")
    spacing = _spacing(affine)
    if not np.isscalar(min_border_fraction) or not 0 < min_border_fraction <= 1:
        raise ValueError("Minimum border fraction must be in (0, 1]")
    if supplied_mask is not None:
        if mask_affine is None:
            raise ValueError("Supplied mask requires explicit same-grid mask_affine")
        _spacing(mask_affine)
        if not np.allclose(mask_affine, affine, rtol=0, atol=1e-6):
            raise ValueError("Supplied mask affine differs from MRI geometry")
        raw = _binary(supplied_mask, "Supplied mask", values.shape)
        background, provenance = None, "SUPPLIED_BINARY_MASK"
    else:
        if mask_affine is not None:
            raise ValueError("mask_affine was supplied without a mask")
        if (recorded_background is None or not np.isscalar(recorded_background)
                or isinstance(recorded_background, (bool, np.bool_))
                or not np.isfinite(recorded_background)):
            raise ValueError("A finite recorded background or supplied brain mask is required")
        from rhuh_qc.intensity import border_background
        background = border_background(values, min_border_fraction=min_border_fraction)
        if background is None or background != float(recorded_background):
            raise ValueError("Recorded background differs or source background is ambiguous")
        raw, provenance = values != background, "RECORDED_BACKGROUND_SUPPORT_PROXY"
    count = int(np.count_nonzero(raw))
    if count == 0:
        raise ValueError("Source brain support is empty")
    return {"raw_support": raw, "status": "SOURCE_SUPPORT_REVIEW_REQUIRED", "provenance": provenance,
            "background": background, "spacing_xyz_mm": spacing.tolist(),
            "counts": {"support_voxels": count, "total_voxels": int(raw.size)},
            "interpretation": "SOURCE_BRAIN_SUPPORT_PROXY_NOT_ANATOMICAL_GROUND_TRUTH"}


def outer_envelope(raw_support):
    """Fill enclosed holes using 26-connected background, leaving raw unchanged.

    Diagonally connected outside background stays outside. No component is
    dropped, dilated or joined; a cavity open to the exterior remains open.
    Filled voxels are inferred geometric envelope, not restored observed tissue.
    """
    raw = _binary(raw_support, "Raw support")
    if not raw.any():
        raise ValueError("Outer envelope is unavailable for empty support")
    return ndimage.binary_fill_holes(raw, structure=np.ones((3, 3, 3), bool)).astype(bool)


def distance_to_outer_envelope(envelope, affine):
    """Distance in mm to envelope-boundary voxel centres, before exclusions.

    Pass the outer_envelope result, never the pathology-subtracted ROI. Surface
    voxels have a missing face neighbour (6-connectivity); array exterior is
    outside. This lattice-centre proxy is not continuous pial-surface distance.
    """
    mask = _binary(envelope, "Outer envelope")
    spacing = _spacing(affine)
    if not mask.any():
        raise ValueError("Outer-envelope distance is unavailable for empty support")
    surface = mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    return ndimage.distance_transform_edt(~surface, sampling=spacing)


def remaining_roi(raw_support, pathology, affine, *, exclusion_ids=(1, 2, 3), margin_mm=0., coverage=None):
    """Available raw support minus known pathology and its physical margin.

    pathology must share this exact XYZ grid and contain hard IDs0/1/2/3.
    Optional coverage is a binary same-grid source-FOV mask. No-lesion and
    disjoint-lesion controls remain no-ops where their margin cannot reach.
    An empty result is NA, never a substituted or enlarged support mask.
    """
    raw = _binary(raw_support, "Raw support")
    labels = _volume(pathology, "Pathology")
    spacing = _spacing(affine)
    if labels.shape != raw.shape:
        raise ValueError("Pathology shape differs from source geometry")
    if not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError("Pathology must contain integer IDs0/1/2/3")
    ids = tuple(exclusion_ids)
    if any(isinstance(value, (bool, np.bool_)) or value not in (1, 2, 3) for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Exclusion IDs must be unique members of 1/2/3")
    if not np.isscalar(margin_mm) or not np.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError("Exclusion margin must be finite and nonnegative millimetres")
    valid = np.ones(raw.shape, bool) if coverage is None else _binary(coverage, "Coverage", raw.shape)
    lesion = np.isin(labels, ids)
    exclusion = lesion.copy()
    if lesion.any() and margin_mm > 0:
        exclusion = ndimage.distance_transform_edt(~lesion, sampling=spacing) <= margin_mm
    common = raw & valid
    roi = common & ~exclusion
    count = int(roi.sum())
    return {"roi": roi, "exclusion": exclusion,
            "status": "MEASURED_REMAINING_ROI_PROXY" if count else "NA_EMPTY_REMAINING_ROI",
            "counts": {"support_voxels": int(raw.sum()), "common_support_voxels": int(common.sum()),
                       "pathology_voxels": int(lesion.sum()), "pathology_outside_support_voxels": int((lesion & ~raw).sum()),
                       "excluded_support_voxels": int((common & exclusion).sum()), "roi_voxels": count},
            "margin_mm": float(margin_mm), "exclusion_ids": list(ids), "spacing_xyz_mm": spacing.tolist(),
            "interpretation": "PATHOLOGY_EXCLUDED_AVAILABLE_TISSUE_NOT_HEALTHY_OR_VOXEL_MATCHED_TISSUE"}
