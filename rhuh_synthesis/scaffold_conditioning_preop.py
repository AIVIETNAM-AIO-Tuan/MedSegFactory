"""EXP-014-A1 preoperative geometry and training-only compatibility measurements."""

import numpy as np
from scipy import ndimage

from . import scaffold_conditioning as SC

SOURCE = "preoperative_core_v1"
CACHE_FORMAT = "EXP-2026-014-conditioning-preop-v1"


def enabled(cfg):
    return cfg["geometry"].get("training_source") == SOURCE


def training_region(arrays, c_ref, cfg, margin_mm):
    """The same pre-only builder used for inference at q=1, or the historical r1 path."""
    if enabled(cfg):
        if float(margin_mm) != float(cfg["geometry"]["fixed_margin_mm"]):
            raise ValueError("The A1 training margin differs from its frozen margin")
        region, record = SC.inference_envelope(
            arrays, 1.0, margin_mm, max_clip=cfg["geometry"]["max_clip_fraction"])
        if not record["valid"]:
            raise SC.StopPipeline("STOP_DATA_REVIEW", "Invalid preoperative training envelope")
        return region
    return SC.train_envelope(c_ref, SC.brain_support(arrays), SC.spacing_of(arrays), margin_mm)


def volume_matched_region(core, support, count, spacing):
    """Select exactly count voxels by signed depth, with global Z,Y,X index tie-breaking."""
    if count < 0 or count > int(support.sum()):
        raise ValueError("Volume budget exceeds the valid preoperative foreground")
    signed = ndimage.distance_transform_edt(~core, sampling=spacing)
    signed -= ndimage.distance_transform_edt(core, sampling=spacing)
    valid = np.flatnonzero(support)
    order = np.lexsort((valid, signed.ravel()[valid]))
    result = np.zeros(core.shape, bool)
    result.ravel()[valid[order[:count]]] = True
    return result


def distance_summary(mask, reference, spacing):
    if not mask.any() or not reference.any():
        return None
    outside = ndimage.distance_transform_edt(~reference, sampling=spacing)
    inside = ndimage.distance_transform_edt(reference, sampling=spacing)
    signed = (outside - inside)[mask]
    return {"unsigned_p50_mm": float(np.median(outside[mask])),
            "unsigned_p95_mm": float(np.percentile(outside[mask], 95)),
            "signed_p05_mm": float(np.percentile(signed, 5)),
            "signed_p50_mm": float(np.median(signed)),
            "signed_p95_mm": float(np.percentile(signed, 95)),
            "max_outside_mm": float(outside[mask].max()),
            "share_deeper_than_5mm": float((signed < -5).mean())}


def coverage(target, region):
    return float((target & region).sum() / target.sum()) if target.any() else None


def audit_row(arrays, c_ref, cfg):
    """Coverage uses the entire real rET label; weak-reference coverage is a geometry invariant."""
    spacing, support, core = SC.spacing_of(arrays), SC.brain_support(arrays), SC.core_of(arrays)
    ret = np.asarray(arrays["label"]) == SC.RET_ID
    margin = float(cfg["geometry"]["fixed_margin_mm"])
    if not core.any():
        raise SC.StopPipeline("STOP_DATA_REVIEW", "Empty preoperative core")
    region, geometry = SC.inference_envelope(arrays, 1.0, margin, max_clip=cfg["geometry"]["max_clip_fraction"])
    old = SC.train_envelope(c_ref, support, spacing, margin)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    row = SC.ladder_row(c_ref, ret, support, spacing, [margin], cfg["geometry"]["min_coverage"])
    row["margins"][str(margin)] = {
        "r_ml": float(region.sum()) * voxel_ml, "coverage_c_ref": coverage(c_ref, region),
        "coverage_ret": coverage(ret, region),
        "pass": bool(geometry["valid"] and c_ref.any() and not (c_ref & ~region).any()
                     and (not ret.any() or coverage(ret, region) >= cfg["geometry"]["min_coverage"]))}
    row.update(k_ml=float(core.sum()) * voxel_ml, brain_share=float(region.sum() / support.sum()),
               geometry_source=SOURCE, preop_geometry_valid=geometry["valid"],
               geometry_problems=geometry["problems"],
               target_compatible=row["margins"][str(margin)]["pass"],
               support_review="REVIEW_REQUIRED" if (ret & ~support).any() else "NO_OUTSIDE_TARGET",
               old_r_ml=float(old.sum()) * voxel_ml, old_coverage_ret=coverage(ret, old),
               c_ref_components=SC.components(c_ref, spacing))
    if ret.any():
        matched = volume_matched_region(core, support, int(old.sum()), spacing)
        row["matched_coverage_ret"] = coverage(ret, matched)
        row["matched_rule"] = "signed_depth_then_flat_ZYX_index"
        row["distance_to_preop"] = distance_summary(ret, core, spacing)
        row["distance_to_weak_cavity"] = distance_summary(ret, c_ref, spacing)
        labels, count = ndimage.label(ret, structure=np.ones((3, 3, 3)))
        row["ret_components"] = []
        for index in range(1, count + 1):
            component = labels == index
            row["ret_components"].append({
                "voxels": int(component.sum()), "ml": float(component.sum()) * voxel_ml,
                "coverage_ret": coverage(component, region), "matched_coverage_ret": coverage(component, matched)})
    return row


def calibration(rows, cfg):
    failed = sorted(t for t, row in rows.items() if not row["target_compatible"])
    return {"margin_mm": float(cfg["geometry"]["fixed_margin_mm"]),
            "status": "STOP_DATA_REVIEW" if failed else "OK",
            "reason": f"preoperative geometry/target compatibility failed: {failed}" if failed else None,
            "geometry_source": SOURCE, "per_case": rows, "ladder": [float(cfg["geometry"]["fixed_margin_mm"])]}


def timing_summary(rows):
    """Day estimates are reported separately from verified-hour eligibility."""
    hours, days = {}, {}
    for row in rows.values():
        stratum = row.get("hours_stratum", "unknown")
        hours[stratum] = hours.get(stratum, 0) + 1
        day = row.get("post_calendar_day_estimate")
        key = "unknown" if day is None else str(day)
        days[key] = days.get(key, 0) + 1
    return {"n": len(rows), "verified_hour_strata": hours, "calendar_days_estimate": days}


def save_overlay(path, arrays, p, cfg, title):
    """Train-only spatial audit on three planes, in a labelled radiological display."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    core = SC.core_of(arrays)
    c_ref = p >= cfg["geometry"]["c_ref_threshold"]
    region = training_region(arrays, c_ref, cfg, cfg["geometry"]["fixed_margin_mm"])
    ret = np.asarray(arrays["label"]) == SC.RET_ID
    centre = np.rint(np.argwhere(core).mean(axis=0)).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(11, 8))
    for row, (image, visit) in enumerate(((arrays["pre_image"], "real pre-op"),
                                         (arrays["post_image"], "registered real post-op"))):
        for axis, name in enumerate(("axial", "coronal", "sagittal")):
            def take(a, axis=axis):
                plane = np.take(a, centre[axis], axis=axis)
                return plane[:, ::-1] if axis < 2 else plane

            ax = axes[row, axis]
            ax.imshow(take(image), origin="lower", cmap="gray", vmin=0, vmax=1)
            for mask, color in ((core, "#33aaff"), (region, "#66dd55"), (c_ref, "#dd55dd"), (ret, "#ff5544")):
                plane = take(mask)
                if plane.any():
                    ax.contour(plane, levels=[0.5], colors=[color], linewidths=0.7)
            ax.set_title(f"{visit} | {name} index {centre[axis]}", fontsize=9)
            ax.set_axis_off()
    fig.legend([Line2D([], [], color=c) for c in ("#33aaff", "#66dd55", "#dd55dd", "#ff5544")],
               ["Pre-op core", "Pre-op envelope", "Weak fluid reference", "Real rET label"],
               loc="lower center", ncol=4, fontsize=9)
    fig.suptitle(title + " | R screen-left in axial/coronal; all measurements use the 3D volume")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94), h_pad=3.5)
    fig.savefig(path, dpi=140)
    plt.close(fig)
