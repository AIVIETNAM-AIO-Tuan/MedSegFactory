"""Sparse intact-tissue correspondences for an exploratory geometry diagnostic.

Voxel-centre NCC peaks are estimates of image correspondence, not material
landmarks. No image is warped, and no surgical tissue is assigned displacement.
Arrays use ZYX; the affine maps XYZ voxel centres to RAS millimetres.
"""

import time
from collections import Counter

import numpy as np
from scipy import ndimage, signal


def _world(points, affine):
    return np.asarray(points)[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]


def _distance_inside(mask, spacing):
    padded = np.pad(mask, 1, constant_values=False)
    return ndimage.distance_transform_edt(padded, sampling=spacing)[1:-1, 1:-1, 1:-1]


def _standard_deviation(image, width):
    mean = ndimage.uniform_filter(image, width, mode="constant", output=np.float64)
    square = ndimage.uniform_filter(np.square(image, dtype=np.float64), width, mode="constant")
    return np.sqrt(np.maximum(square - mean * mean, 0)).astype(np.float32)


def _centres(valid, exclusion_distance, spacing, cfg):
    half = cfg["patch_voxels"] // 2
    allowed = valid & (exclusion_distance > cfg["lesion_exclusion_mm"])
    complete = ndimage.minimum_filter(allowed, size=cfg["patch_voxels"], mode="constant", cval=0)
    return (complete & (_distance_inside(valid, spacing) > cfg["foreground_erosion_mm"])
            & (exclusion_distance > cfg["lesion_exclusion_mm"] + half * max(spacing)))


def _best(template, target, target_centres, target_sd, around, cfg):
    """NCC at every valid target centre in a bounded local search, via FFT."""
    half, radius = cfg["patch_voxels"] // 2, cfg["search_voxels"]
    low = np.maximum(around - radius, half)
    high = np.minimum(around + radius, np.asarray(target.shape) - half - 1)
    if np.any(high < low):
        return None, "no_valid_target"
    positions = tuple(slice(int(a), int(b) + 1) for a, b in zip(low, high, strict=True))
    valid = target_centres[positions] & (target_sd[positions] >= cfg["patch_std_min"])
    if not valid.any():
        return None, "no_valid_target"
    cube = tuple(slice(int(a - half), int(b + half) + 1) for a, b in zip(low, high, strict=True))
    kernel = (template - np.mean(template, dtype=np.float64)).astype(np.float32)
    energy = float(np.sum(np.square(kernel, dtype=np.float64)))
    if energy < template.size * cfg["patch_std_min"] ** 2:
        return None, "low_source_variance"
    numerator = signal.fftconvolve(target[cube], kernel[::-1, ::-1, ::-1], mode="valid")
    denominator = np.sqrt(energy * template.size) * target_sd[positions]
    scores = np.full(numerator.shape, -np.inf, np.float64)
    scores[valid] = np.clip(numerator[valid] / denominator[valid], -1.0, 1.0)
    local = np.asarray(np.unravel_index(np.argmax(scores), scores.shape))
    point = local + low
    ncc = float(scores[tuple(local)])
    if ncc < cfg["ncc_min"]:
        return None, "low_ncc"
    if np.any(point == low) or np.any(point == high):
        return None, "search_boundary"
    z, y, x = np.ogrid[tuple(slice(0, n) for n in scores.shape)]
    outside = ((z - local[0]) ** 2 + (y - local[1]) ** 2 + (x - local[2]) ** 2
               > cfg["peak_exclusion_voxels"] ** 2)
    alternative = scores[outside & valid]
    runner_up = max(-1.0, float(np.max(alternative))) if alternative.size else -1.0
    gap = ncc - runner_up
    if gap < cfg["peak_gap_min"]:
        return None, "ambiguous_peak"
    return {"point": point, "ncc": ncc, "gap": gap}, None


def _patch(image, centre, half):
    return image[tuple(slice(int(c - half), int(c + half) + 1) for c in centre)]


def match_points(pre_zyx, post_zyx, pre_valid, post_valid, pre_label, post_label, affine, cfg_matching):
    """Match full intact patches, using fixed deterministic near/far anchor caps.

    ``budget_seconds`` is an optional runtime-only bound. Returned settings omit
    it, so resuming with less remaining time does not change logical identity.
    A budget stop retains accepted rows and all attempted-point denominators.
    """
    began = time.perf_counter()
    cfg = dict(cfg_matching)
    budget = cfg.pop("budget_seconds", float("inf"))
    cfg.setdefault("block_mm", 32.0)
    pre, post = (np.asarray(a, np.float32) for a in (pre_zyx, post_zyx))
    valid_pre, valid_post = (np.asarray(a, bool) for a in (pre_valid, post_valid))
    labels_pre, labels_post = (np.asarray(a) for a in (pre_label, post_label))
    affine = np.asarray(affine, float)
    arrays = (pre, post, valid_pre, valid_post, labels_pre, labels_post)
    if (pre.ndim != 3 or any(a.shape != pre.shape for a in arrays)
            or not np.isfinite(pre).all() or not np.isfinite(post).all()
            or affine.shape != (4, 4) or not np.isfinite(affine).all()):
        raise ValueError("Matching needs finite, identically shaped 3D arrays and a finite 4x4 affine")
    if not all(np.issubdtype(a.dtype, np.integer) for a in (labels_pre, labels_post)):
        raise ValueError("Pathology labels must be integer arrays")
    spacing_xyz = np.linalg.norm(affine[:3, :3], axis=0)
    if np.any(spacing_xyz <= 0) or not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError("A nonsingular homogeneous voxel-to-RAS affine is required")
    direction = affine[:3, :3] / spacing_xyz
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5):
        raise ValueError("Physical-distance masking requires an orthogonal nonsingular affine")
    width = cfg["patch_voxels"]
    if (not isinstance(width, int) or width < 3 or width % 2 != 1
            or cfg["stride_voxels"] < 1 or cfg["search_voxels"] < 1 or cfg["block_mm"] <= 0):
        raise ValueError("Patch width must be odd >=3; stride, search and block size must be positive")
    spacing, half = spacing_xyz[::-1], width // 2
    core = np.isin(labels_pre, [1, 3])
    pathology = (labels_pre != 0) | (labels_post != 0)
    distance = ndimage.distance_transform_edt(~pathology, sampling=spacing) if pathology.any() else np.full(pre.shape, np.inf)
    core_distance = ndimage.distance_transform_edt(~core, sampling=spacing) if core.any() else np.full(pre.shape, np.inf)
    centre_pre = _centres(valid_pre, distance, spacing, cfg)
    centre_post = _centres(valid_post, distance, spacing, cfg)
    sd_pre, sd_post = _standard_deviation(pre, width), _standard_deviation(post, width)
    grid = np.zeros(pre.shape, bool)
    grid[tuple(slice(half, n - half, cfg["stride_voxels"]) for n in pre.shape)] = True
    source = centre_pre & grid
    rng = np.random.default_rng(cfg["seed"])
    counts, anchors = {}, []
    for region, mask, cap in (
            ("near", (core_distance > cfg["lesion_exclusion_mm"]) & (core_distance <= cfg["far_mm"]), cfg["max_near"]),
            ("far", core_distance > cfg["far_mm"], cfg["max_far"])):
        points = np.argwhere(source & mask)
        eligible = len(points)
        if len(points) > cap:
            points = points[np.sort(rng.choice(len(points), size=cap, replace=False))]
        counts[region] = {"eligible": eligible, "selected": len(points), "attempted": 0, "accepted": 0, "rejected": {}}
        anchors.extend((region, p) for p in points)
    rows, rejection = [], {"near": Counter(), "far": Counter()}
    status = "COMPLETE" if core.any() else "NO_PRE_CORE"
    if not core.any():
        anchors = []
    for region, p in anchors:
        if time.perf_counter() - began >= budget:
            status = "BUDGET_REVIEW"
            break
        counts[region]["attempted"] += 1
        if sd_pre[tuple(p)] < cfg["patch_std_min"]:
            rejection[region]["low_source_variance"] += 1
            continue
        forward, reason = _best(_patch(pre, p, half), post, centre_post, sd_post, p, cfg)
        if reason:
            rejection[region][reason] += 1
            continue
        q = forward["point"]
        backward, reason = _best(_patch(post, q, half), pre, centre_pre, sd_pre, q, cfg)
        if reason:
            rejection[region]["reverse_" + reason] += 1
            continue
        ras = _world(np.stack([p, q, backward["point"]]), affine)
        reverse_mm = float(np.linalg.norm(ras[2] - ras[0]))
        if reverse_mm > cfg["reverse_tolerance_mm"]:
            rejection[region]["nonmutual"] += 1
            continue
        fit_block = bool(np.floor((p * spacing) / cfg["block_mm"]).astype(int).sum() % 2 == 0)
        rows.append({"p_zyx": p.tolist(), "q_zyx": q.tolist(), "p_ras_mm": ras[0].tolist(),
                     "q_ras_mm": ras[1].tolist(), "region": region, "fit_block": fit_block,
                     "ncc": forward["ncc"], "gap": forward["gap"], "reverse_mm": reverse_mm,
                     "reverse_ncc": backward["ncc"], "reverse_gap": backward["gap"]})
        counts[region]["accepted"] += 1
    for region, counter in counts.items():
        counter["rejected"] = dict(sorted(rejection[region].items()))
    return {"status": status, "rows": rows, "counts": counts, "settings": cfg,
            "geometry": {"affine_xyz_to_ras_mm": affine.tolist(), "spacing_zyx_mm": spacing.tolist(),
                         "shape_zyx": list(pre.shape), "peak_coordinates": "voxel_centres",
                         "block_origin": "frame_voxel_origin"}, "elapsed_seconds": time.perf_counter() - began}


def _fit(p, q, affine):
    if affine:
        design = np.c_[p, np.ones(len(p))]
        if np.linalg.matrix_rank(design) < 4:
            return None
        parameters = np.linalg.lstsq(design, q, rcond=None)[0]
        matrix = np.eye(4)
        matrix[:3, :] = parameters.T
    else:
        pm, qm = p.mean(axis=0), q.mean(axis=0)
        if np.linalg.matrix_rank(p - pm) < 2:
            return None
        u, _, vt = np.linalg.svd((p - pm).T @ (q - qm))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = qm - rotation @ pm
    return matrix


def _prediction(p, matrix):
    return p @ matrix[:3, :3].T + matrix[:3, 3]


def _ransac(p, q, cfg, affine):
    minimum = 4 if affine else 3
    rng = np.random.default_rng(cfg["seed"])
    best, selected = (-1, -np.inf), None
    for _ in range(cfg["ransac_trials"]):
        sample = rng.choice(len(p), minimum, replace=False)
        matrix = _fit(p[sample], q[sample], affine)
        if matrix is None:
            continue
        error = np.linalg.norm(q - _prediction(p, matrix), axis=1)
        inlier = error <= cfg["inlier_mm"]
        if inlier.sum() < minimum:
            continue
        score = (int(inlier.sum()), -float(np.median(error[inlier])))
        if score > best:
            best, selected = score, inlier
    if selected is None or selected.sum() < minimum:
        return None
    matrix = _fit(p[selected], q[selected], affine)
    if matrix is None:
        return None
    error = np.linalg.norm(q - _prediction(p, matrix), axis=1)
    return matrix, error <= cfg["inlier_mm"]


def _summary(vectors):
    if not len(vectors):
        return {"n": 0, "median_mm": None, "p90_mm": None, "median_ras_mm": None}
    norms = np.linalg.norm(vectors, axis=1)
    return {"n": len(vectors), "median_mm": float(np.median(norms)), "p90_mm": float(np.percentile(norms, 90)),
            "median_ras_mm": np.median(vectors, axis=0).tolist()}


def analyze_matches(record, cfg_fit):
    """Fit on FAR checkerboard blocks; summarize independent held-out blocks.

    The result estimates residual image alignment, not a physical deformation.
    All correspondences, including fit outliers, remain in readout denominators.
    """
    rows = [dict(row) for row in record["rows"]]
    p = np.asarray([r["p_ras_mm"] for r in rows], float).reshape(-1, 3)
    q = np.asarray([r["q_ras_mm"] for r in rows], float).reshape(-1, 3)
    near = np.asarray([r["region"] == "near" for r in rows], bool)
    far = ~near
    fitting = far & np.asarray([r["fit_block"] for r in rows], bool)
    heldout = far & ~fitting
    counts = {"near": int(near.sum()), "far_fit": int(fitting.sum()), "far_heldout": int(heldout.sum())}
    groups = {"near": near, "far_fit": fitting, "far_heldout": heldout, "all": np.ones(len(rows), bool)}
    raw = q - p
    result = {"status": "COMPLETE", "counts": counts, "settings": dict(cfg_fit), "rows": rows,
              "raw": {name: _summary(raw[mask]) for name, mask in groups.items()}, "rigid": None, "affine": None}
    insufficient = (counts["far_fit"] < cfg_fit["minimum_fit"]
                    or counts["far_heldout"] < cfg_fit["minimum_heldout_far"]
                    or counts["near"] < cfg_fit["minimum_near"])
    if record["status"] != "COMPLETE" or insufficient:
        result["status"] = record["status"] if record["status"] != "COMPLETE" else "INSUFFICIENT_CORRESPONDENCE"
        return result
    for kind in ("rigid", "affine"):
        fitted = _ransac(p[fitting], q[fitting], cfg_fit, kind == "affine")
        if fitted is None:
            result["status"] = "DEGENERATE_FIT"
            continue
        matrix, inlier = fitted
        residual = q - _prediction(p, matrix)
        linear = matrix[:3, :3]
        item = {"matrix_pre_ras_to_post_ras": matrix.tolist(), "translation_ras_mm": matrix[:3, 3].tolist(),
                "fit_inliers": int(inlier.sum()), "fit_total": int(fitting.sum()),
                "determinant": float(np.linalg.det(linear)), "singular_values": np.linalg.svd(linear, compute_uv=False).tolist(),
                "residual": {name: _summary(residual[mask]) for name, mask in groups.items()}}
        if kind == "rigid":
            item["rotation_angle_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(linear) - 1) / 2, -1, 1))))
        else:
            item["linear_ras"] = linear.tolist()
            item["gram_minus_identity"] = (linear.T @ linear - np.eye(3)).tolist()
        result[kind] = item
        for row, vector in zip(rows, residual, strict=True):
            row[kind + "_residual_ras_mm"] = vector.tolist()
            row[kind + "_residual_norm_mm"] = float(np.linalg.norm(vector))
            row["residual_" + kind + "_ras_mm"] = vector.tolist()
    return result
