"""Three-plane presentation of support proxies and same-visit MRI candidates."""
from pathlib import Path

import nibabel as nib
import numpy as np


def _canonical(image, arrays):
    ref = nib.as_closest_canonical(image)
    converted = {}
    for name, values in arrays.items():
        data = np.asarray(values)
        if data.shape != image.shape:
            raise ValueError("Display array differs from MRI grid")
        item = nib.as_closest_canonical(nib.Nifti1Image(data.astype(np.float32), image.affine))
        if not np.allclose(item.affine, ref.affine):
            raise ValueError("Display array physical frame differs")
        converted[name] = np.asarray(item.dataobj)
    return ref.get_fdata(dtype=np.float32), ref.affine, converted


def _planes(values, centre):
    x, y, z = centre
    return values[::-1, :, z].T, values[::-1, y, :].T, values[x, :, :].T


def _window(values, support):
    selected = values[np.asarray(support, bool) & np.isfinite(values)]
    if not len(selected):
        raise ValueError("No supported finite MRI display values")
    low, high = np.percentile(selected, (1, 99))
    if high <= low:
        raise ValueError("MRI display window has no spread")
    return np.clip((values - low) / (high - low), 0, 1), [float(low), float(high)]


def _contour(axis, plane, colour):
    mask = np.asarray(plane, bool)
    if mask.any() and not mask.all():
        axis.contour(mask, levels=[.5], colors=[colour], linewidths=.7)


def render_visit(folder, case, role, image, label, raw_support, envelope, remaining_far, *, baseline=None):
    """Review each visit in its own recorded frame, without inferring tissue motion."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    arrays = {"label": label, "raw": raw_support, "envelope": envelope, "roi": remaining_far}
    if baseline is not None:
        arrays["baseline"] = baseline
    values, affine, data = _canonical(image, arrays)
    raw = data["raw"] > 0
    core = np.isin(data["label"], (1, 3))
    points = np.argwhere(core if core.any() else raw)
    centre = np.rint(points.mean(0)).astype(int)
    normalized, window = _window(values, raw)
    spacing = nib.affines.voxel_sizes(affine)
    aspects = (spacing[1]/spacing[0], spacing[2]/spacing[0], spacing[2]/spacing[1])
    names = ["MRI", "Source support / outer envelope / known pathology", "Pathology-excluded support, 10 mm"]
    if baseline is not None:
        names.append("Saved anatomy>0 baseline; not whole-brain support")
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.7*len(names)))
    fig.subplots_adjust(top=.92, bottom=.07, hspace=.25, wspace=.03)
    for row, title in enumerate(names):
        for col, (view, plane_name, aspect) in enumerate(zip(_planes(normalized, centre),
                              ("Axial", "Coronal", "Sagittal"), aspects, strict=True)):
            axis = axes[row, col]
            axis.imshow(view, cmap="gray", origin="lower", interpolation="nearest", vmin=0, vmax=1, aspect=aspect)
            if row == 1:
                for key, colour in (("raw", "cyan"), ("envelope", "orange"), ("label", "magenta")):
                    _contour(axis, _planes(data[key] > 0, centre)[col], colour)
            elif row == 2:
                roi = _planes(data["roi"] > 0, centre)[col]
                axis.imshow(np.ma.masked_where(~roi, roi), cmap=ListedColormap(["lime"]),
                            origin="lower", alpha=.23, vmin=0, vmax=1, aspect=aspect, interpolation="nearest")
            elif row == 3:
                _contour(axis, _planes(data["baseline"] > 0, centre)[col], "yellow")
                _contour(axis, _planes(core, centre)[col], "magenta")
            axis.set_title(title + "\n" + plane_name, fontsize=9)
            axis.axis("off")
    world = nib.affines.apply_affine(affine, centre)
    fig.suptitle(f"{case} {role.upper()} | own recorded frame | R screen-left axial/coronal\n"
                 f"RAS {np.round(world, 2).tolist()} | source/envelope/remaining ROI are proxies", fontsize=11)
    fig.legend(handles=[Line2D([0], [0], color=c, label=n) for c, n in
                         (("cyan", "Raw support"), ("orange", "Outer envelope"), ("magenta", "Known pathology"))],
               loc="lower center", ncol=3)
    path = Path(folder) / f"{role}_support.png"
    fig.savefig(path, dpi=115)
    plt.close(fig)
    return {"path": path.name, "centre_xyz_canonical": centre.tolist(), "centre_ras": world.tolist(),
            "display_window_p1_p99": window, "meaning": "Support QC only, not healthy tissue or pial validation"}


def render_native(folder, case, role, reference, labels, support, images, arms):
    """Full reference-grid review; native skull/head is not hidden by masking."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    values, affine, data = _canonical(reference, {"label": labels, "support": support})
    roi = np.isin(data["label"], (1, 3))
    points = np.argwhere(roi if roi.any() else data["support"] > 0)
    centre = np.rint(points.mean(0)).astype(int)
    spacing = nib.affines.voxel_sizes(affine)
    aspects = (spacing[1]/spacing[0], spacing[2]/spacing[0], spacing[2]/spacing[1])
    rows = ["reference", "original", "rigid", "affine"]
    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    fig.subplots_adjust(top=.94, bottom=.03, hspace=.25, wspace=.03)
    for row, name in enumerate(rows):
        if name == "reference":
            current, _window_bounds = _window(values, data["support"] > 0)
            description = "Distributed same-visit MRI reference"
        elif name in images:
            item = nib.Nifti1Image(np.asarray(images[name], np.float32), reference.affine)
            actual, _, _ = _canonical(item, {})
            current, _window_bounds = _window(actual, data["support"] > 0)
            metric = arms[name].get("heldout_negative_MI")
            metric_text = "NA" if metric is None else f"{metric:.4f}"
            description = f"{name} | heldout negative MI {metric_text}"
        else:
            for axis in axes[row]:
                axis.text(.5, .5, name + ": " + arms.get(name, {}).get("status", "NOT_AVAILABLE"),
                          transform=axis.transAxes, ha="center", va="center")
                axis.axis("off")
            continue
        for col, (view, plane_name) in enumerate(zip(_planes(current, centre),
                                                   ("Axial", "Coronal", "Sagittal"), strict=True)):
            axis = axes[row, col]
            axis.imshow(view, cmap="gray", origin="lower", interpolation="nearest", vmin=0, vmax=1, aspect=aspects[col])
            _contour(axis, _planes(data["label"] > 0, centre)[col], "magenta")
            axis.set_title(description + "\n" + plane_name, fontsize=9)
            axis.axis("off")
    fig.suptitle(f"{case} {role.upper()} | SAME-VISIT native -> MRI reference candidates\n"
                 "Patient labels fixed in reference frame; no clinical alignment or brain-shift claim", fontsize=11)
    path = Path(folder) / f"{role}_native_alignment.png"
    fig.savefig(path, dpi=115)
    plt.close(fig)
    return {"path": path.name, "centre_ras": nib.affines.apply_affine(affine, centre).tolist()}
