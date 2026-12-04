"""Exact historical focal-anchor replication with frozen automatic methods.

This is post-hoc candidate comparison, not independent anatomical validation.
Coordinates refer to the parent's full pre-derived RAS frame throughout.
"""

import hashlib
import time
from io import BytesIO
from pathlib import Path

import numpy as np

from .brain_shift_audit import _checked, robust_image
from .brain_shift_features import match_points_features
from .brain_shift_source import load_inputs
from .manifest import canonical_json, file_sha256, write_once_json

PARENT_POINT_IDS = (142, 144, 145)  # Displayed M identifiers are one-based row labels.


def focal_crop(shape, anchors, affine, margin=32):
    """Return safe crop slices/origin/affine without changing physical points."""
    anchors = np.asarray(anchors, int)
    shape, affine = np.asarray(shape, int), np.asarray(affine, float)
    if (shape.shape != (3,) or anchors.ndim != 2 or anchors.shape[1] != 3
            or not len(anchors) or np.any(anchors < 0) or np.any(anchors >= shape)
            or affine.shape != (4, 4) or not np.isfinite(affine).all() or margin < 1):
        raise ValueError("Finite geometry and in-frame ZYX focal anchors are required")
    low = np.maximum(anchors.min(axis=0) - margin, 0)
    high = np.minimum(anchors.max(axis=0) + margin + 1, shape)
    crop_affine = affine.copy()
    crop_affine[:3, 3] = affine[:3, :3] @ low[::-1] + affine[:3, 3]
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True)), low, crop_affine


def residual_from_far_fit(p_ras, q_ras, matrix):
    """Subtract an existing far-region point mapping, never fit focal anchors."""
    p, q, matrix = np.asarray(p_ras), np.asarray(q_ras), np.asarray(matrix)
    return q - (matrix[:3, :3] @ p + matrix[:3, 3])


def foreground_window(image, support):
    """Median +/- three robust SD on explicit foreground, never image != 0."""
    image, support = np.asarray(image), np.asarray(support, bool)
    if image.shape != support.shape or not support.any() or not np.isfinite(image).all():
        raise ValueError("Display needs finite MRI and nonempty explicit foreground")
    values = image[support]
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    if scale <= 0:
        raise ValueError("Display foreground has no robust spread")
    return [median - 3 * scale, median + 3 * scale]


def _draw_context(path, pre, post, points, *, foregrounds, name, radius=20):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(18, 12.5), facecolor="white")
    axes = fig.subplots(len(points), 6)
    limits = [foreground_window(image, support)
              for image, support in zip((pre, post), foregrounds, strict=True)]
    for row_index, point in enumerate(points):
        p = np.asarray(point["p_full_zyx"])
        q = np.asarray(point.get("q_full_zyx", p))
        for visit, (image, center, window) in enumerate(zip((pre, post), (p, q), limits, strict=True)):
            for axis in range(3):
                ax = axes[row_index, visit * 3 + axis]
                retained = [i for i in range(3) if i != axis]
                lo = np.maximum(center - radius, 0)
                hi = np.minimum(center + radius + 1, image.shape)
                sl = [slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True)]
                sl[axis] = int(center[axis])
                plane = image[tuple(sl)]
                y = center[retained[0]] - lo[retained[0]]
                x = center[retained[1]] - lo[retained[1]]
                if axis < 2:
                    plane = plane[:, ::-1]
                    x = plane.shape[1] - 1 - x
                ax.imshow(plane, origin="lower", cmap="gray", vmin=window[0], vmax=window[1],
                          interpolation="nearest")
                ax.axhline(y, color="cyan", lw=0.6, alpha=.8)
                ax.axvline(x, color="cyan", lw=0.6, alpha=.8)
                state = "pre" if visit == 0 else ("post matched" if point["accepted"] else "post SAME p / REJECTED")
                ax.set_title(f"M{point['parent_index']} {state}\n"
                             f"{('axial', 'coronal', 'sagittal')[axis]} index {center[axis]}", fontsize=8)
                ax.set_axis_off()
    fig.suptitle(f"T12 {name} | exact historical focal anchors | post-hoc, not expert landmarks",
                 fontsize=13, y=.98)
    text = []
    for point in points:
        status = (f"q={point['q_full_zyx']}; raw RAS={point['raw_vector_ras_mm']} mm"
                  if point["accepted"] else f"REJECTED: {point.get('reason', 'unknown')}")
        text.append(f"M{point['parent_index']}: p={point['p_full_zyx']}; {status}")
    fig.text(.5, .025, "\n".join(text) + "\nR screen-left in axial/coronal. "
             "Matched panels centred at q; rejected stay at p. Foreground median +/-3 robust SD; no labels.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=.02, right=.99, bottom=.15, top=.92, wspace=.16, hspace=.40)
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=130)
    path.write_bytes(stream.getvalue())
    fig.clear()
    return {"sha256": file_sha256(path), "windows": {"pre": limits[0], "post": limits[1]},
            "window_method": "explicit_source_foreground_median_plus_minus_3_MAD_SD"}


def run_focal_probe(*, dataset_root, output_dir, repo_root, automatic_run_dir, parent_run_dir):
    """Replicate three parent candidates using all frozen automatic-panel settings."""
    out, repo = Path(output_dir).resolve(), Path(repo_root).resolve()
    automatic, parent_run = Path(automatic_run_dir).resolve(), Path(parent_run_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new immutable focal probe folder")
    cfg = _checked(automatic / "config.json")
    if cfg["target"] != "T12" or cfg["status"] != "frozen_diagnostic":
        raise ValueError("Only the approved frozen T12 panel is supported")
    parent_cfg = _checked(automatic / "parent_config.json")
    historical = _checked(parent_run / "report.json")
    old_rows = historical["primary"]["analysis"]["rows"]
    # Only public point identifiers are stored in code. Patient coordinates are
    # read from the hash-verified private historical record, never hardcoded.
    anchors_by_id = {point_id: old_rows[point_id - 1]["p_zyx"] for point_id in PARENT_POINT_IDS}
    arrays, sequences, source = load_inputs(dataset_root, parent_cfg)
    source_saved = _checked(automatic / "source_private.json")
    if canonical_json(source) != canonical_json(source_saved):
        raise ValueError("Focal probe source does not match the automatic run")
    out.mkdir(parents=True, exist_ok=True)
    anchors = np.asarray(list(anchors_by_id.values()), int)
    sl, low, affine = focal_crop(arrays["pre_label"].shape, anchors, arrays["frame_affine"])
    identity = {"case": "T12", "purpose": "posthoc_parent_focal_replication",
                "parent_report_sha256": file_sha256(parent_run / "report.json"),
                "automatic_config_sha256": file_sha256(automatic / "config.json"),
                "source_record_sha256": file_sha256(automatic / "source_private.json"),
                "module_hashes_UTF8_LF": {name: hashlib.sha256(
                    (repo / "rhuh_synthesis" / name).read_text(encoding="utf-8").encode()).hexdigest()
                    for name in ("brain_shift_focal.py", "brain_shift_features.py", "brain_shift_matches.py")},
                "crop_origin_full_zyx": low.tolist(), "crop_shape_zyx": list(arrays["pre_label"][sl].shape),
                "crop_affine_xyz_to_RAS": affine.tolist(), "crop_margin_voxels": 32,
                "parent_point_index_convention": "displayed_M_ID_equals_zero_based_report_row_plus_one"}
    write_once_json(out / "identity.json", identity)
    units, files = {}, {}
    start = time.perf_counter()
    for panel in cfg["real_panel"]:
        tag, channel, method = panel["name"], panel["channel"], panel["method"]
        pre, vp = sequences["pre"][channel]
        post, vq = sequences["post"][channel]
        vq = vq & arrays["post_support"]
        pre_scaled, _ = robust_image(pre, vp)
        post_scaled, _ = robust_image(post, vq)
        settings = dict(cfg["matching"], patch_voxels=panel["patch_voxels"], budget_seconds=120)
        record = match_points_features(pre_scaled[sl], post_scaled[sl], vp[sl], vq[sl],
            arrays["pre_label"][sl], arrays["label"][sl], affine, settings,
            method=method, anchors_zyx=anchors - low)
        accepted = {tuple(r["p_zyx"]): r for r in record["rows"]}
        attempts = {tuple(a["p_zyx"]): a for a in record["attempts"]}
        primary_path = automatic / "automatic_units" / f"{tag}.json"
        primary = _checked(primary_path) if primary_path.exists() else None
        points = []
        for index, p in anchors_by_id.items():
            crop_p = tuple(np.asarray(p) - low)
            attempt = attempts.get(crop_p, {})
            row = accepted.get(crop_p)
            point = {"parent_index": index, "p_full_zyx": p, "accepted": row is not None,
                     "parent_q_full_zyx": old_rows[index - 1]["q_zyx"],
                     "parent_raw_vector_ras_mm": (np.asarray(old_rows[index - 1]["q_ras_mm"])
                                                   - old_rows[index - 1]["p_ras_mm"]).tolist(),
                     "attempt": attempt}
            if row is not None:
                q = np.asarray(row["q_zyx"]) + low
                raw = np.asarray(row["q_ras_mm"]) - row["p_ras_mm"]
                old_target = np.asarray(old_rows[index - 1]["q_ras_mm"])
                point.update(q_full_zyx=q.tolist(), raw_vector_ras_mm=raw.tolist(),
                             raw_norm_mm=float(np.linalg.norm(raw)),
                             target_disagreement_with_parent_mm=float(np.linalg.norm(
                                 np.asarray(row["q_ras_mm"]) - old_target)), match=row)
                point["far_fit_readout"] = {}
                for kind in ("rigid", "affine"):
                    fit = primary.get("analysis", {}).get(kind) if primary else None
                    if fit is not None:
                        vector = residual_from_far_fit(row["p_ras_mm"], row["q_ras_mm"],
                                                       fit["matrix_pre_ras_to_post_ras"])
                        point["far_fit_readout"][kind] = {"vector_ras_mm": vector.tolist(),
                                                               "norm_mm": float(np.linalg.norm(vector))}
            else:
                point["reason"] = attempt.get("reason", "unattempted")
            points.append(point)
        unit = {"identity": identity, "name": tag, "record": record, "points": points,
                "far_fit_source": {"path": primary_path.relative_to(automatic).as_posix(),
                                   "available": primary is not None,
                                   "sha256": file_sha256(primary_path) if primary else None}}
        png = f"{tag}_context.png"
        display = _draw_context(out / png, pre, post, points, foregrounds=(vp, vq), name=tag)
        files[png] = display["sha256"]
        unit["display"] = display
        write_once_json(out / f"{tag}.json", unit)
        files[f"{tag}.json"] = file_sha256(out / f"{tag}.json")
        units[tag] = points
    result = {"identity": identity, "case": "T12", "patients": 1, "points": 3,
              "status": "POSTHOC_AUTOMATIC_CANDIDATES_NOT_VALIDATED_LANDMARKS",
              "variants": units, "files": files, "elapsed_seconds": time.perf_counter() - start,
              "limitations": ["Historical focal candidates were selected after the parent analysis",
                  "Methods share source data; agreement is not independent biological validation",
                  "Crop encloses the full forward/reverse and descriptor footprints; scaling uses full source",
                  "Rejected points are retained, never assigned displacement",
                  "Any far-fit matrix is read from the separate primary unit, never fit on these focal points"]}
    write_once_json(out / "report.json", result)
    return result
