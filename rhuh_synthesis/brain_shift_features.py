"""Automatic correspondence sensitivity, not validated tissue displacement.

The six-neighbour descriptor is a MIND-style conceptual adaptation, not an
exact reproduction. Arrays are ZYX; voxel-to-world affines map XYZ to RAS mm.
Complete descriptor/patch footprints exclude invalid and labelled tissue.
"""

import time
from collections import Counter

import numpy as np
from scipy import ndimage, signal

from .brain_shift_matches import _best, _centres, _patch, _standard_deviation, _world


def self_similarity_descriptor(image_zyx, *, sigma=0.8, truncate=2.0):
    """Return six local self-similarities in [6,Z,Y,X], with no clipping of MRI.

    Each raw distance is a Gaussian average of the squared intensity difference
    to one immediate axis neighbour. Subtract the channel minimum, divide by
    the mean of positive raw distances, and exponentiate the negative ratio.
    The scale floor is relative to this image's nonzero local distances; hence
    positive gain/offset invariance is retained up to floating-point roundoff.
    Reflection/roll boundaries must be excluded using a halo of three voxels
    for the frozen sigma=.8, truncate=2, neighbour-radius=1 recipe.
    """
    image = np.asarray(image_zyx, np.float32)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError("Descriptor requires a finite 3D scalar image")
    if sigma <= 0 or truncate <= 0:
        raise ValueError("Descriptor Gaussian parameters must be positive")
    distances = np.empty((6, *image.shape), np.float32)
    channel = 0
    for axis in range(3):
        for shift in (-1, 1):
            delta = image - np.roll(image, shift, axis=axis)
            distances[channel] = ndimage.gaussian_filter(
                delta * delta, sigma=sigma, truncate=truncate, mode="reflect")
            channel += 1
    positive = distances > 0
    count = positive.sum(axis=0)
    scale = np.divide(distances.sum(axis=0, dtype=np.float64), count,
                      out=np.zeros(image.shape, np.float64), where=count > 0)
    nonzero = scale[scale > 0]
    floor = max(float(np.mean(nonzero)) * 1e-6, np.finfo(np.float32).tiny) if nonzero.size else 1.0
    scale = np.maximum(scale, floor)
    distances -= distances.min(axis=0)
    distances /= scale[None]
    np.negative(distances, out=distances)
    np.exp(distances, out=distances)
    return distances


def _descriptor_best(template, target, target_centres, target_square, around, cfg):
    """Find minimum mean squared descriptor difference using local FFT sums."""
    half, radius = cfg["patch_voxels"] // 2, cfg["search_voxels"]
    shape = np.asarray(target.shape[1:])
    low = np.maximum(around - radius, half)
    high = np.minimum(around + radius, shape - half - 1)
    if np.any(high < low):
        return None, "no_valid_target"
    positions = tuple(slice(int(a), int(b) + 1) for a, b in zip(low, high, strict=True))
    valid = target_centres[positions]
    if not valid.any():
        return None, "no_valid_target"
    cube = tuple(slice(int(a - half), int(b + half) + 1) for a, b in zip(low, high, strict=True))
    cross = np.zeros(tuple(high - low + 1), np.float64)
    for channel in range(len(target)):
        cross += signal.fftconvolve(target[(channel, *cube)], template[channel, ::-1, ::-1, ::-1],
                                    mode="valid")
    cross /= template.size
    distances = target_square[positions] + float(np.mean(np.square(template, dtype=np.float64))) - 2 * cross
    distances = np.maximum(distances, 0)
    distances[~valid] = np.inf
    local = np.asarray(np.unravel_index(np.argmin(distances), distances.shape))
    point, mse = local + low, float(distances[tuple(local)])
    if mse > cfg["descriptor_mse_max"]:
        return None, "high_descriptor_mse"
    if np.any(point == low) or np.any(point == high):
        return None, "search_boundary"
    z, y, x = np.ogrid[tuple(slice(0, n) for n in distances.shape)]
    outside = ((z - local[0]) ** 2 + (y - local[1]) ** 2 + (x - local[2]) ** 2
               > cfg["peak_exclusion_voxels"] ** 2)
    alternative = distances[outside & valid]
    if not alternative.size:
        return None, "no_distinct_alternative"
    gap = float(alternative.min()) - mse
    if gap < cfg["descriptor_gap_min"]:
        return None, "ambiguous_peak"
    return {"point": point, "mse": mse, "gap": gap}, None


def _inputs(pre, post, valid_pre, valid_post, labels_pre, labels_post, affine, cfg, method):
    arrays = (post, valid_pre, valid_post, labels_pre, labels_post)
    if (pre.ndim != 3 or any(a.shape != pre.shape for a in arrays)
            or not np.isfinite(pre).all() or not np.isfinite(post).all()
            or affine.shape != (4, 4) or not np.isfinite(affine).all()):
        raise ValueError("Matching requires finite same-grid 3D arrays and a finite 4x4 affine")
    if not all(np.issubdtype(a.dtype, np.integer) for a in (labels_pre, labels_post)):
        raise ValueError("Pathology labels must be integer arrays")
    spacing_xyz = np.linalg.norm(affine[:3, :3], axis=0)
    if (np.any(spacing_xyz <= 0) or not np.allclose(affine[3], [0, 0, 0, 1])
            or not np.allclose((affine[:3, :3] / spacing_xyz).T @ (affine[:3, :3] / spacing_xyz),
                               np.eye(3), atol=1e-5)):
        raise ValueError("Physical masking requires an orthogonal nonsingular homogeneous affine")
    width = cfg["patch_voxels"]
    if (method not in ("ncc", "descriptor") or not isinstance(width, int) or width < 3 or width % 2 != 1
            or not isinstance(cfg["stride_voxels"], int) or cfg["stride_voxels"] < 1
            or not isinstance(cfg["search_voxels"], int) or cfg["search_voxels"] < 1
            or cfg["block_mm"] <= 0 or cfg["far_mm"] <= 0
            or cfg["max_near"] < 0 or cfg["max_far"] < 0
            or cfg["reverse_tolerance_mm"] < 0 or cfg["lesion_exclusion_mm"] < 0):
        raise ValueError("Invalid matching method, window, search, sampling or physical bounds")
    return spacing_xyz


def _feature_centres(valid, distance, spacing, cfg, method):
    if method == "ncc":
        return _centres(valid, distance, spacing, cfg)
    # Gaussian radius round(truncate*sigma)=2 plus the neighbour radius=1.
    # Eroding allowed voxels first then the patch ensures *every* input sample
    # used by any feature voxel is intact and valid, including diagonal corners.
    allowed = valid & (distance > cfg["lesion_exclusion_mm"])
    feature_valid = ndimage.minimum_filter(allowed, size=7, mode="constant", cval=0)
    complete = ndimage.minimum_filter(feature_valid, size=cfg["patch_voxels"], mode="constant", cval=0)
    return complete & _centres(valid, distance, spacing, cfg)


def match_points_features(pre_zyx, post_zyx, pre_valid, post_valid, pre_label, post_label,
                          affine, cfg_matching, *, method="descriptor", anchors_zyx=None,
                          pre_features=None, post_features=None):
    """Return parent-compatible matches and all attempted anchors/rejections.

    Explicit integer ``anchors_zyx`` bypass the random caps/grid and allow
    paired same-anchor sensitivity checks. They never bypass footprint/texture
    validity. Cached descriptors, if supplied, must use the frozen recipe.
    No native mapping or biologically validated tissue landmark is inferred.
    """
    began = time.perf_counter()
    cfg = dict(cfg_matching)
    budget = cfg.pop("budget_seconds", float("inf"))
    defaults = {"block_mm": 32., "descriptor_mse_max": .20, "descriptor_gap_min": .005,
                "foreground_erosion_mm": 0., "lesion_exclusion_mm": 0.,
                "patch_std_min": .05, "ncc_min": .70, "peak_gap_min": .03,
                "peak_exclusion_voxels": 2, "reverse_tolerance_mm": 1.5,
                "far_mm": 30., "seed": 20261204, "max_near": 128, "max_far": 256}
    for name, value in defaults.items():
        cfg.setdefault(name, value)
    pre, post = (np.asarray(a, np.float32) for a in (pre_zyx, post_zyx))
    vp, vq = (np.asarray(a, bool) for a in (pre_valid, post_valid))
    lp, lq = (np.asarray(a) for a in (pre_label, post_label))
    affine = np.asarray(affine, float)
    spacing_xyz = _inputs(pre, post, vp, vq, lp, lq, affine, cfg, method)
    spacing, half = spacing_xyz[::-1], cfg["patch_voxels"] // 2
    core = np.isin(lp, (1, 3))
    pathology = (lp != 0) | (lq != 0)
    distance = (ndimage.distance_transform_edt(~pathology, sampling=spacing) if pathology.any()
                else np.full(pre.shape, np.inf))
    core_distance = (ndimage.distance_transform_edt(~core, sampling=spacing) if core.any()
                     else np.full(pre.shape, np.inf))
    cp = _feature_centres(vp, distance, spacing, cfg, method)
    cq = _feature_centres(vq, distance, spacing, cfg, method)
    sd_pre, sd_post = _standard_deviation(pre, cfg["patch_voxels"]), _standard_deviation(post, cfg["patch_voxels"])
    # Source and target need measurable scalar texture even for descriptors.
    cq &= sd_post >= cfg["patch_std_min"]
    counts = {name: {"eligible": 0, "selected": 0, "attempted": 0, "accepted": 0, "rejected": {}}
              for name in ("near", "far")}
    candidates, anchors = {}, []
    for name, mask in (("near", (core_distance > cfg["lesion_exclusion_mm"]) & (core_distance <= cfg["far_mm"])),
                       ("far", core_distance > cfg["far_mm"])):
        candidates[name] = mask
    if anchors_zyx is None:
        grid = np.zeros(pre.shape, bool)
        grid[tuple(slice(half, n - half, cfg["stride_voxels"]) for n in pre.shape)] = True
        rng = np.random.default_rng(cfg["seed"])
        for name, mask in candidates.items():
            points = np.argwhere(cp & grid & mask)
            counts[name]["eligible"] = len(points)
            cap = cfg[f"max_{name}"]
            if len(points) > cap:
                points = points[np.sort(rng.choice(len(points), size=cap, replace=False))]
            anchors.extend((name, point) for point in points)
    else:
        explicit = np.asarray(anchors_zyx)
        if explicit.size == 0:
            explicit = np.empty((0, 3), int)
        if (explicit.ndim != 2 or explicit.shape[1] != 3 or not np.issubdtype(explicit.dtype, np.integer)
                or np.any(explicit < 0) or np.any(explicit >= np.asarray(pre.shape))):
            raise ValueError("Explicit anchors must be in-frame integer ZYX coordinates")
        if len(np.unique(explicit, axis=0)) != len(explicit):
            raise ValueError("Explicit anchors must be unique")
        for point in explicit:
            name = "near" if core_distance[tuple(point)] <= cfg["far_mm"] else "far"
            anchors.append((name, point))
        for name, mask in candidates.items():
            counts[name]["eligible"] = int(sum(cp[tuple(p)] and mask[tuple(p)] for n, p in anchors if n == name))
    for name, _ in anchors:
        counts[name]["selected"] += 1
    status = "COMPLETE" if core.any() else "NO_PRE_CORE"
    if not core.any():
        anchors = []
    feature_pre, feature_post, square_pre, square_post = None, None, None, None
    if method == "descriptor" and anchors:
        feature_pre = self_similarity_descriptor(pre) if pre_features is None else np.asarray(pre_features, np.float32)
        feature_post = self_similarity_descriptor(post) if post_features is None else np.asarray(post_features, np.float32)
        for feature in (feature_pre, feature_post):
            if feature.shape != (6, *pre.shape) or not np.isfinite(feature).all():
                raise ValueError("Descriptor cache must be finite [6,Z,Y,X] from the frozen recipe")
        square_pre = ndimage.uniform_filter(np.square(feature_pre, dtype=np.float64).mean(axis=0),
                                           cfg["patch_voxels"], mode="constant")
        square_post = ndimage.uniform_filter(np.square(feature_post, dtype=np.float64).mean(axis=0),
                                            cfg["patch_voxels"], mode="constant")
    rows, attempts = [], []
    rejection = {name: Counter() for name in counts}
    for name, point in anchors:
        if time.perf_counter() - began >= budget:
            status = "BUDGET_REVIEW"
            break
        counts[name]["attempted"] += 1
        attempt = {"p_zyx": point.tolist(), "region": name, "accepted": False,
                   "distance_to_pre_core_mm": float(core_distance[tuple(point)]),
                   "distance_to_pathology_mm": float(distance[tuple(point)])}
        reason = None
        forward, backward = None, None
        if not cp[tuple(point)]:
            reason = "invalid_source_footprint"
        elif sd_pre[tuple(point)] < cfg["patch_std_min"]:
            reason = "low_source_variance"
        elif method == "ncc":
            forward, reason = _best(_patch(pre, point, half), post, cq, sd_post, point, cfg)
        else:
            template = np.stack([_patch(channel, point, half) for channel in feature_pre])
            forward, reason = _descriptor_best(template, feature_post, cq, square_post, point, cfg)
        if forward is not None:
            q = forward["point"]
            attempt["q_zyx"] = q.tolist()
            attempt["forward"] = {k: v for k, v in forward.items() if k != "point"}
            if method == "ncc":
                backward, backward_reason = _best(_patch(post, q, half), pre,
                                                   cp & (sd_pre >= cfg["patch_std_min"]), sd_pre, q, cfg)
            else:
                template = np.stack([_patch(channel, q, half) for channel in feature_post])
                backward, backward_reason = _descriptor_best(template, feature_pre,
                    cp & (sd_pre >= cfg["patch_std_min"]), square_pre, q, cfg)
            if backward_reason:
                reason = "reverse_" + backward_reason
            else:
                ras = _world(np.stack([point, q, backward["point"]]), affine)
                reverse_mm = float(np.linalg.norm(ras[2] - ras[0]))
                attempt["reverse_mm"] = reverse_mm
                if reverse_mm > cfg["reverse_tolerance_mm"]:
                    reason = "nonmutual"
                else:
                    fit_block = bool(np.floor((point * spacing) / cfg["block_mm"]).astype(int).sum() % 2 == 0)
                    row = {"p_zyx": point.tolist(), "q_zyx": q.tolist(), "p_ras_mm": ras[0].tolist(),
                           "q_ras_mm": ras[1].tolist(), "region": name, "fit_block": fit_block,
                           "gap": forward["gap"], "reverse_mm": reverse_mm,
                           "reverse_gap": backward["gap"],
                           "distance_to_pre_core_mm": attempt["distance_to_pre_core_mm"],
                           "distance_to_pathology_mm": attempt["distance_to_pathology_mm"]}
                    if method == "ncc":
                        row.update(ncc=forward["ncc"], reverse_ncc=backward["ncc"])
                    else:
                        row.update(descriptor_mse=forward["mse"], reverse_descriptor_mse=backward["mse"])
                    rows.append(row)
                    counts[name]["accepted"] += 1
                    attempt["accepted"] = True
        if reason:
            rejection[name][reason] += 1
            attempt["reason"] = reason
        attempts.append(attempt)
    for name, counter in rejection.items():
        counts[name]["rejected"] = dict(sorted(counter.items()))
    return {"status": status, "method": method, "rows": rows, "attempts": attempts,
            "counts": counts, "settings": cfg,
            "geometry": {"affine_xyz_to_ras_mm": affine.tolist(), "spacing_zyx_mm": spacing.tolist(),
                         "shape_zyx": list(pre.shape), "peak_coordinates": "voxel_centres",
                         "block_origin": "frame_voxel_origin",
                         "descriptor_halo_voxels": 3 if method == "descriptor" else 0},
            "elapsed_seconds": time.perf_counter() - began}
