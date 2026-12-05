"""Point-anchored synthetic intervention geometry; no biological motion claim.

Masks use ZYX array order; affines map XYZ voxel centres to RAS millimetres.
Translation anchors describe different geometric objects, not homologous tissue.
No patient data, registration fitting, neural model or cavity truth lives here.
"""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .scaffold_conditioning import dilate_mm, edit_field


def _mask(values, name):
    result = np.asarray(values)
    if result.ndim != 3 or not result.size or not np.isin(result, (0, 1)).all():
        raise ValueError(name + " must be a nonempty 3D binary ZYX array")
    return result.astype(bool, copy=False)


def _affine(values):
    matrix = np.asarray(values, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], rtol=0, atol=1e-8)):
        raise ValueError("A finite homogeneous XYZ-to-RAS-mm affine is required")
    spacing = np.linalg.norm(matrix[:3, :3], axis=0)
    if np.any(spacing <= 0):
        raise ValueError("Affine axes must have positive spacing")
    direction = matrix[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), rtol=0, atol=1e-6):
        raise ValueError("Orthogonal affine axes are required; shear is not supported")
    return matrix


def _point(value, name):
    point = np.asarray(value, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(name + " must contain three finite RAS-mm coordinates")
    return point


def _world(indices_zyx, affine):
    return np.asarray(indices_zyx)[..., ::-1] @ affine[:3, :3].T + affine[:3, 3]


def centroid_ras(mask_zyx, affine_xyz):
    """Centroid of binary voxel centres, including full orientation and origin."""
    mask, affine = _mask(mask_zyx, "Mask"), _affine(affine_xyz)
    points = np.argwhere(mask)
    if not len(points):
        raise ValueError("An empty mask has no centroid")
    return _world(points.mean(axis=0), affine).tolist()


def displacement_parameters(pre_ras, post_ras):
    """RAS vector and its spherical angles; angles are not object rotations."""
    delta = _point(post_ras, "POST anchor") - _point(pre_ras, "PRE anchor")
    distance = float(np.linalg.norm(delta))
    return {"delta_ras_mm": delta.tolist(), "distance_mm": distance,
            "azimuth_deg": math.degrees(math.atan2(delta[1], delta[0])) if distance else None,
            "elevation_deg": math.degrees(math.atan2(delta[2], np.hypot(delta[0], delta[1]))) if distance else None,
            "angle_convention": "azimuth atan2(A,R); elevation atan2(S,sqrt(R^2+A^2)); not tissue rotation"}


def translate_template(core_zyx, affine, delta_ras_mm, q=1.0):
    """Scale uniformly by q**(1/3) about the PRE centroid, then translate.

    An independent unbounded-frame bounding box is rasterized by the inverse
    physical map, using nearest voxel centres (half-voxel ties toward +index).
    Its complete count is retained before intersection with the original frame.
    This distinguishes scale/rasterization effects from frame clipping. No brain
    support clipping, component removal or anatomical warp is performed.
    """
    core, matrix = _mask(core_zyx, "PRE core"), _affine(affine)
    delta = _point(delta_ras_mm, "Translation")
    if not np.isscalar(q) or not np.isfinite(q) or q <= 0:
        raise ValueError("q must be a finite positive volume factor")
    points = np.argwhere(core)
    if not len(points):
        raise ValueError("Empty PRE core")
    centre = points.mean(axis=0)
    shift = np.linalg.solve(matrix[:3, :3], delta)[::-1]
    length = float(q) ** (1./3.)
    low = np.floor(centre + shift + length*(points.min(0)-.5-centre)).astype(int)-1
    high = np.ceil(centre + shift + length*(points.max(0)+.5-centre)).astype(int)+1
    box_shape = high-low+1
    if np.prod(box_shape.astype(float)) > 50_000_000:
        raise ValueError("Transformed template exceeds the bounded 50-million-voxel rasterization")
    target = np.moveaxis(np.indices(tuple(box_shape)), 0, -1) + low
    source = np.floor(centre+(target-centre-shift)/length+.5).astype(int)
    inside = np.all((source >= 0) & (source < core.shape), axis=-1)
    complete = np.zeros(tuple(box_shape), bool)
    complete[inside] = core[tuple(source[inside].T)]
    moved_indices = np.argwhere(complete) + low
    kept = moved_indices[np.all((moved_indices >= 0) & (moved_indices < core.shape), axis=1)]
    output = np.zeros_like(core)
    if len(kept):
        output[tuple(kept.T)] = True
    n, full, count = len(points), len(moved_indices), len(kept)
    c_pre = _world(centre, matrix)
    desired = c_pre + delta
    c_after = _world(kept.mean(0), matrix) if count else None
    c_unclipped = _world(moved_indices.mean(0), matrix) if full else None
    voxel_ml = abs(float(np.linalg.det(matrix[:3, :3])))/1000.
    record = {"q": float(q), "length_factor": length, "delta_ras_mm": delta.tolist(),
        "voxel_shift_zyx": shift.tolist(), "source_voxels": n,
        "unclipped_reference_voxels": full, "kept_voxels": count, "frame_exterior_voxels": full-count,
        "source_ml": n*voxel_ml, "unclipped_reference_ml": full*voxel_ml, "kept_ml": count*voxel_ml,
        "retained_volume_ratio": count/full if full else None,
        "volume_ratio_to_source": count/n, "unclipped_volume_ratio_to_source": full/n,
        "clip_fraction": 1.-count/full if full else None,
        "c_pre": c_pre.tolist(), "c_desired": desired.tolist(),
        "c_after": c_after.tolist() if c_after is not None else None,
        "c_unclipped": c_unclipped.tolist() if c_unclipped is not None else None,
        "centroid_error_mm": float(np.linalg.norm(c_after-desired)) if count else None,
        "unclipped_centroid_error_mm": float(np.linalg.norm(c_unclipped-desired)) if full else None,
        "status": "EMPTY_RASTERIZED_TEMPLATE" if not full else "EMPTY_AFTER_FRAME_CLIP" if not count else "SYNTHETIC_GEOMETRY_ONLY",
        "interpolation": "NEAREST; inverse physical scale+translation, half-voxel ties toward +index",
        "clip_denominator": "complete rasterized template before original-frame clipping"}
    return output, record


def intervention_masks(template_zyx, spacing_zyx, margin_mm, ramp_mm=10.):
    """Raw-frame intervention R and transition F; no brain-support clipping."""
    template = _mask(template_zyx, "Template")
    spacing = np.asarray(spacing_zyx, float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite mm spacings")
    if not np.isfinite(margin_mm) or margin_mm < 0 or not np.isfinite(ramp_mm) or ramp_mm <= 0:
        raise ValueError("Margin must be nonnegative and ramp positive, in mm")
    region = dilate_mm(template, spacing, float(margin_mm))
    field, weight, distance = edit_field(region, np.ones(template.shape, bool), spacing, float(ramp_mm))
    return {"R": region, "F": field, "weight": weight, "distance_mm": distance}


def point_coverage(R, affine, points_ras, valid_fov, tolerance_mm=2.):
    """Full-denominator positive-point coverage, including unobservable points.

    A point is observable only if its nearest voxel lies inside the frame and
    declared acquisition FOV. Coverage accepts that voxel inside R, or distance
    to an R boundary voxel centre <= tolerance_mm. Distances use physical RAS
    centres and never change the region or select points. Empty R/points stay
    explicit; a missing-FOV point never passes because zero fill looks dark.
    """
    region, matrix = _mask(R, "Intervention region"), _affine(affine)
    fov = _mask(valid_fov, "Source FOV")
    if fov.shape != region.shape:
        raise ValueError("Source FOV shape differs from intervention region")
    if not np.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise ValueError("Point uncertainty must be finite and nonnegative mm")
    points = np.asarray(points_ras, float)
    if points.size == 0:
        points = np.empty((0, 3), float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Evidence points must have shape [N,3] in finite RAS mm")
    boundary = region & ~ndimage.binary_erosion(region, structure=ndimage.generate_binary_structure(3, 1))
    tree = cKDTree(_world(np.argwhere(boundary), matrix)) if boundary.any() else None
    inverse = np.linalg.inv(matrix)
    index_xyz = points @ inverse[:3, :3].T + inverse[:3, 3]
    nearest = np.floor(index_xyz[:, ::-1]+.5).astype(int)
    rows = []
    for number, (point, index) in enumerate(zip(points, nearest, strict=True)):
        inside = bool(np.all((index >= 0) & (index < region.shape)))
        observable = inside and bool(fov[tuple(index)])
        in_region = inside and bool(region[tuple(index)])
        distance = 0. if in_region else float(tree.query(point)[0]) if tree is not None else None
        within = in_region or (distance is not None and distance <= float(tolerance_mm)+1e-9)
        rows.append({"index": number, "point_ras_mm": point.tolist(), "nearest_voxel_zyx": index.tolist(),
                     "inside_frame": inside, "observable": observable, "in_region": in_region,
                     "distance_to_region_mm": distance, "within_tolerance": bool(within),
                     "covered": bool(observable and within)})
    n = len(rows)
    observed = sum(r["observable"] for r in rows)
    covered = sum(r["covered"] for r in rows)
    return {"status": "NA_EMPTY_POINTS" if not n else "EMPTY_REGION" if not region.any() else "POINT_PROXY_ONLY",
            "denominator": n, "observable": observed, "missing_fov": n-observed, "covered": covered,
            "coverage": covered/n if n else None, "observable_fraction": observed/n if n else None,
            "coverage_among_observable": covered/observed if observed else None,
            "tolerance_mm": float(tolerance_mm), "points": rows,
            "denominator_definition": "all declared check points, including missing FOV; centre anchor excluded by caller"}
