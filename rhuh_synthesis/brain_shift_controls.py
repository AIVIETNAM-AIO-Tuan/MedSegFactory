"""Known-motion image controls; never anatomical ground truth for a real pair."""

import numpy as np
from scipy import ndimage


def crop_control_source(image, valid, label, affine, width):
    """Fixed core-centred crop preserving XYZ-to-RAS physical coordinates."""
    core = np.isin(label, (1, 3))
    if not core.any():
        raise ValueError("Control source needs preoperative core")
    shape = np.asarray(image.shape)
    size = np.minimum(shape, int(width))
    centre = np.argwhere(core).mean(axis=0)
    low = np.clip(np.rint(centre - size / 2).astype(int), 0, shape - size)
    slices = tuple(slice(int(a), int(a + n)) for a, n in zip(low, size, strict=True))
    frame = np.array(affine, dtype=float, copy=True)
    frame[:3, 3] += frame[:3, :3] @ low[::-1]
    return (np.asarray(image[slices], np.float32), np.asarray(valid[slices], bool),
            np.asarray(label[slices]).copy(), frame, low)


def _hole_centre(valid, label, matching):
    """Select intact source anchor before the missing-tissue stress is applied."""
    half = matching["patch_voxels"] // 2
    halo = int(matching["descriptor_halo_voxels"])
    radius = half + halo
    allowed = np.asarray(valid, bool) & (label == 0)
    complete = ndimage.minimum_filter(allowed, size=2 * radius + 1, mode="constant", cval=0)
    grid = np.zeros(valid.shape, bool)
    grid[tuple(slice(half, n - half, matching["stride_voxels"]) for n in valid.shape)] = True
    points = np.argwhere(complete & grid)
    if not len(points):
        raise ValueError("No intact full-footprint control anchor for hole stress")
    centre = np.argwhere(np.isin(label, (1, 3))).mean(axis=0)
    return points[np.argmin(np.sum((points - centre) ** 2, axis=1))]


def make_control(image, valid, label, affine, settings, matching, name):
    """Return a synthetic target and an analytic source-to-target point map.

    Local shear is q_y = p_y + a*exp(-((p_z-c_z)^2+(p_x-c_x)^2)/(2*s^2)).
    Its inverse is exact because the displacement is independent of y.
    """
    source = np.asarray(image, np.float32)
    support = np.asarray(valid, bool)
    grid = np.indices(source.shape, dtype=np.float32)
    sampling = grid.copy()
    translation = np.asarray(settings["translation_zyx_voxels"], float)
    spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)[::-1]
    if not np.allclose(spacing, 1) or not np.allclose(np.asarray(affine)[:3, :3], np.eye(3)):
        raise ValueError("Frozen +A control shear/hole requires the axis-aligned RAS 1 mm frame")
    core_centre = np.argwhere(np.isin(label, (1, 3))).mean(axis=0)
    hole_centre = _hole_centre(support, label, matching)
    hole = np.zeros(source.shape, bool)
    if name == "translation":
        sampling -= translation[:, None, None, None]
    elif name == "local_shear":
        exponent = ((grid[0] - core_centre[0]) ** 2 + (grid[2] - core_centre[2]) ** 2)
        shear = settings["shear_max_A_mm"] * np.exp(-exponent / (2 * settings["shear_sigma_mm"] ** 2))
        sampling[1] -= shear
    elif name not in {"identity", "gain_offset", "blur", "missing_tissue"}:
        raise ValueError("Unknown known-motion control")
    outside = float(np.median(source[~support])) if (~support).any() else float(source.min())
    target = ndimage.map_coordinates(source, sampling, order=1, mode="constant", cval=outside)
    target_valid = ndimage.map_coordinates(support.astype(np.uint8), sampling, order=0, mode="constant", cval=0) > 0
    target_label = ndimage.map_coordinates(label, sampling, order=0, mode="constant", cval=0)
    if name == "gain_offset":
        target[support] = settings["gain"] * source[support] + settings["offset"]
    elif name == "blur":
        target = ndimage.gaussian_filter(source, settings["blur_sigma_voxels"], mode="nearest")
    elif name == "missing_tissue":
        squared = sum((grid[i] - hole_centre[i]) ** 2 for i in range(3))
        hole = squared <= settings["hole_radius_mm"] ** 2
        target[hole] = outside
        # Deliberately do not remove the hole from support/pathology. The
        # measuring instrument must reject uncertainty without an oracle mask.
    metadata = {"name": name, "translation_zyx_voxels": translation.tolist(),
                "shear_centre_zyx": core_centre.tolist(), "hole_centre_zyx": hole_centre.tolist(),
                "hole_voxels": int(hole.sum()), "support_recomputed_from_intensity": False,
                "true_motion": "analytic_source_to_target; missing-tissue has no surviving correspondence in hole"}
    return {"target": target, "valid": target_valid, "label": target_label,
            "hole": hole, "metadata": metadata}


def true_target_points(points, metadata, settings):
    points = np.asarray(points, float).reshape(-1, 3)
    target = points.copy()
    if metadata["name"] == "translation":
        target += metadata["translation_zyx_voxels"]
    elif metadata["name"] == "local_shear":
        centre = metadata["shear_centre_zyx"]
        distance = (points[:, 0] - centre[0]) ** 2 + (points[:, 2] - centre[2]) ** 2
        target[:, 1] += settings["shear_max_A_mm"] * np.exp(-distance / (2 * settings["shear_sigma_mm"] ** 2))
    return target


def error_summary(errors):
    values = np.asarray(errors, float)
    return {"n": int(values.size), "median_mm": float(np.median(values)) if values.size else None,
            "p90_mm": float(np.percentile(values, 90)) if values.size else None,
            "over_2mm_fraction": float((values > 2).mean()) if values.size else None}


def focused_hole_anchors(image, valid, label, control, matching, method, baseline_attempts):
    """Prospective stress sensitivity: explicitly expose valid erased centres.

    Keep the original instrument anchor set and add eligible grid neighbours
    around the deterministic hole centre. Select from source only, before any
    target matching. Invalid original source points never pad the denominator.
    """
    half = matching["patch_voxels"] // 2
    radius = half + (matching["descriptor_halo_voxels"] if method == "descriptor" else 0)
    complete = ndimage.minimum_filter(valid & (label == 0), size=2 * radius + 1, mode="constant", cval=0)
    centre = np.asarray(control["metadata"]["hole_centre_zyx"])
    offsets = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T
    candidates = centre + offsets * matching["stride_voxels"]
    points = [a["p_zyx"] for a in baseline_attempts]
    for p in candidates:
        if np.any(p < 0) or np.any(p >= np.asarray(valid.shape)) or not complete[tuple(p)]:
            continue
        patch = image[tuple(slice(int(c - half), int(c + half + 1)) for c in p)]
        if patch.std() >= matching["patch_std_min"]:
            points.append(p.tolist())
    return np.unique(np.asarray(points, int).reshape(-1, 3), axis=0).tolist()


def score_control(record, control, affine, settings, footprint_radius):
    """Score saved estimates against analytic motion; retain missing-data counts."""
    rows = record["rows"]
    points = np.asarray([r["p_zyx"] for r in rows], float).reshape(-1, 3)
    observed = np.asarray([r["q_zyx"] for r in rows], float).reshape(-1, 3)
    expected = true_target_points(points, control["metadata"], settings)
    linear = np.asarray(affine, float)[:3, :3]
    errors = np.linalg.norm((observed - expected)[:, ::-1] @ linear.T, axis=1)
    for row, truth, error in zip(rows, expected, errors, strict=True):
        row["true_q_zyx"] = truth.tolist()
        row["vector_error_mm"] = float(error)
    grouped = {region: error_summary([r["vector_error_mm"] for r in rows if r["region"] == region])
               for region in ("near", "far")}
    checks = []

    def adequate(summary):
        return (summary["n"] > 0 and summary["median_mm"] <= settings["median_error_max_mm"]
                and summary["p90_mm"] <= settings["p90_error_max_mm"]
                and summary["over_2mm_fraction"] <= settings["error_over_2mm_fraction_max"])

    overall = error_summary(errors)
    name = control["metadata"]["name"]
    if name != "missing_tissue":
        checks.extend([grouped["near"]["n"] >= settings["minimum_near"],
                       grouped["far"]["n"] >= settings["minimum_far"], adequate(overall)])
    result = {"all": overall, "regions": grouped, "missing_tissue": None, "strong_motion": None}
    if name == "local_shear":
        true_norm = np.linalg.norm((expected - points)[:, ::-1] @ linear.T, axis=1)
        strong = error_summary(errors[true_norm >= 2])
        checks.extend([strong["n"] >= 12, adequate(strong)])
        result["strong_motion"] = strong
    if name == "missing_tissue":
        touches = ndimage.maximum_filter(control["hole"], size=2 * footprint_radius + 1, mode="constant", cval=0)
        attempts = record.get("attempts", [])
        affected_attempts = [a for a in attempts if touches[tuple(a["p_zyx"])]]
        affected = np.asarray([touches[tuple(r["p_zyx"])] for r in rows], bool)
        erased = np.asarray([control["hole"][tuple(r["p_zyx"])] for r in rows], bool)
        # At an erased centre there is no surviving tissue correspondence,
        # including when the algorithm returns an apparent zero displacement.
        bad = int((((errors > 2) & affected) | erased).sum())
        count = len(affected_attempts)
        accepted = int(affected.sum())
        missing = {"attempted_affected": count, "accepted_affected": accepted,
                   "rejected_affected": count - accepted, "accepted_error_over_2mm": int((errors[affected] > 2).sum()),
                   "attempted_erased_centres": sum(bool(control["hole"][tuple(a["p_zyx"])]) for a in affected_attempts),
                   "accepted_erased_centres": int(erased.sum()),
                   "false_correspondences_or_error_over_2mm": bad,
                   "wrong_over_all_affected_attempts": bad / count if count else None,
                   "accepted_affected_error": error_summary(errors[affected]),
                   "outside_hole_footprint_error": error_summary(errors[~affected]),
                   "interpretation": "footprint overlap alone is not wrong; accepted erased centres are false correspondences"}
        checks.extend([count > 0, bool(count and bad / count <= settings["error_over_2mm_fraction_max"]),
                       missing["outside_hole_footprint_error"]["n"] >= 12,
                       adequate(missing["outside_hole_footprint_error"])])
        result["missing_tissue"] = missing
    result["engineering_gate"] = "PASS" if all(checks) and record["status"] == "COMPLETE" else "FAIL_OR_INSUFFICIENT"
    return result
