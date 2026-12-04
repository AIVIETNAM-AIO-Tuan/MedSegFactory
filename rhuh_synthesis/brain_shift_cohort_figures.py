"""All-case geometry review plots; no fitting, scoring or tissue annotation.

Arrays are ZYX in the recorded positive RAS 1 mm frame. Axial screen-up is
anterior (+A), whereas coronal/sagittal screen-up is superior (+S).
"""

import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.figure import Figure

from .brain_shift_figures import _plane
from .brain_shift_focal import foreground_window
from .manifest import file_sha256, write_once_json

PLANES = ("axial", "coronal", "sagittal")


def _side_display(case_summary):
    """Copy supplied subgroup metadata for display, never infer laterality."""
    summary = {} if case_summary is None else case_summary
    side = summary.get("side_proxy", {})
    metadata = {"affected_side": side.get("affected_side", "not supplied"),
                "stratum": summary.get("stratum", side.get("stratum", "not supplied")),
                "meaning": side.get("meaning", "provided display metadata, not anatomical adjudication"),
                "source": "provided case summary; no figure-side recomputation"}
    text = f"affected-side proxy: {metadata['affected_side']} | {metadata['stratum']}"
    return metadata, text


def case_planes(label, affine):
    """Pre-only fixed plane indices and physical coordinates, not landmarks."""
    label, affine = np.asarray(label), np.asarray(affine, float)
    core = np.isin(label, (1, 3))
    if (label.ndim != 3 or not core.any() or affine.shape != (4, 4)
            or not np.isfinite(affine).all()
            or not np.allclose(affine[:3, :3], np.eye(3), atol=1e-6)
            or not np.allclose(affine[3], [0, 0, 0, 1])):
        raise ValueError("Review planes require pre-core and the recorded positive RAS 1 mm frame")
    centroid = np.argwhere(core).mean(axis=0)
    centre = np.clip(np.rint(centroid).astype(int), 0, np.asarray(label.shape) - 1)
    world = affine[:3, :3] @ centre[::-1] + affine[:3, 3]
    axial = np.clip(centre[0] + np.array([-8, 0, 8]), 0, label.shape[0] - 1)
    return {"pre_core_centroid_zyx": centroid.tolist(), "rounded_pre_core_centre_zyx": centre.tolist(),
            "rounded_centre_RAS_mm": world.tolist(), "axial_context_indices": axial.tolist(),
            "selection": "rounded pre-core centroid, fixed before post-op inspection",
            "orientation": {"axial": "R screen-left; +A screen-up",
                            "coronal": "R screen-left; +S screen-up",
                            "sagittal": "+A screen-right; +S screen-up"}}


def _orient(ax, axis):
    left, right, bottom, top = (("R", "L", "P", "A"), ("R", "L", "I", "S"),
                              ("P", "A", "I", "S"))[axis]
    for text, x, y in ((left, .025, .5), (right, .975, .5), (bottom, .5, .025), (top, .5, .975)):
        ax.text(x, y, text, transform=ax.transAxes, ha="center", va="center", color="white", fontsize=9,
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": .65, "pad": 1})


def _view(ax, image, axis, index, window, affine, role, subtitle=None):
    ax.imshow(_plane(image, axis, index), origin="lower", cmap="gray", vmin=window[0], vmax=window[1],
              interpolation="nearest")
    coordinate_axis = (2, 1, 0)[axis]
    coordinate_name = ("S", "A", "R")[axis]
    world = affine[coordinate_axis, coordinate_axis] * index + affine[coordinate_axis, 3]
    title = f"{role} | {PLANES[axis]} index {index}\n{coordinate_name} = {world:.1f} mm"
    if subtitle:
        title += f"\n{subtitle}"
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    _orient(ax, axis)


def _save(fig, root, name):
    path = root / name
    if path.exists():
        raise FileExistsError("Review figures are immutable; use a new output folder")
    fig.savefig(path, dpi=120, facecolor="white")
    fig.clear()
    return file_sha256(path)


def _coverage(root, shape, affine, case, side_display=None):
    """Project all attempted anchors, with rejected anchors retained visibly."""
    fig = Figure(figsize=(14, 8), constrained_layout=True)
    axes = fig.subplots(2, 3)
    for row, name in enumerate(("t1ce_ncc7", "t1ce_descriptor7")):
        path = root / "automatic_units" / f"{name}.json"
        unit = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        record, analysis = unit.get("record", {}), unit.get("analysis", {})
        accepted = {tuple(item["p_zyx"]) for item in record.get("rows", [])}
        attempts = record.get("attempts", [])
        for axis, ax in enumerate(axes[row]):
            for state, color, size in ((False, "#b8b8b8", 12), (True, "#16739a", 22)):
                points = np.asarray([a["p_zyx"] for a in attempts if (tuple(a["p_zyx"]) in accepted) == state],
                                    float).reshape(-1, 3)
                world = points[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]
                horizontal, vertical = ((0, 1), (0, 2), (1, 2))[axis]
                ax.scatter(world[:, horizontal], world[:, vertical], c=color, s=size,
                           label=f"{'accepted' if state else 'rejected'} n={len(points)}", alpha=.7)
            near = [item for item in analysis.get("rows", [])
                    if item["region"] == "near" and "rigid_residual_ras_mm" in item]
            if near:
                p = np.asarray([item["p_ras_mm"] for item in near])
                vector = np.asarray([item["rigid_residual_ras_mm"] for item in near])
                horizontal, vertical = ((0, 1), (0, 2), (1, 2))[axis]
                ax.quiver(p[:, horizontal], p[:, vertical], vector[:, horizontal], vector[:, vertical],
                          color="#d86520", angles="xy", scale_units="xy", scale=1, width=.003,
                          label="near residual; not ground truth")
            horizontal, vertical = ((0, 1), (0, 2), (1, 2))[axis]
            ax.set_xlabel(f"{'RAS'[horizontal]} (mm)")
            ax.set_ylabel(f"{'RAS'[vertical]} (mm)")
            ax.set_aspect("equal", adjustable="box")
            if axis < 2:
                ax.invert_xaxis()
            ax.set_title(f"{name} | {PLANES[axis]} projection", fontsize=10)
            if not attempts:
                ax.text(.5, .5, "NO UNIT / NO ATTEMPTS", transform=ax.transAxes, ha="center")
            if axis == 0:
                ax.legend(fontsize=7)
    context = f"\n{side_display}" if side_display else ""
    fig.suptitle(f"{case} | all source-anchor projections, not a single MRI slice{context}\n"
                 "R screen-left in axial/coronal; axial up = +A; rejected does not mean zero movement", fontsize=12)
    return fig


def render_cohort_case(case_root, arrays, sequences, case_summary=None):
    """Save two MRI grids and a coverage plot from an already defined case."""
    root = Path(case_root)
    case = root.name
    if not re.fullmatch(r"T\d{2}", case):
        raise ValueError("Case directory must be a deidentified T00-style training alias")
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=False)
    affine = np.asarray(arrays["frame_affine"], float)
    geometry = case_planes(arrays["pre_label"], affine)
    display_metadata, display_text = _side_display(case_summary)
    shape = np.asarray(arrays["pre_label"]).shape
    pairs, windows = {}, {}
    for role in ("pre", "post"):
        image, support = sequences[role]["t1ce"]
        image, support = np.asarray(image), np.asarray(support, bool)
        if image.shape != shape or support.shape != shape:
            raise ValueError("Review images/support do not share the case geometry")
        window = foreground_window(image, support)
        pairs[role] = image
        windows[role] = {"low": float(window[0]), "high": float(window[1]),
                         "method": "explicit source foreground median +/-3 robust MAD"}
    centre = geometry["rounded_pre_core_centre_zyx"]
    files = {}
    for mode in ("three_plane_context", "axial_context"):
        fig = Figure(figsize=(12, 8), constrained_layout=True)
        axes = fig.subplots(2, 3)
        for row, role in enumerate(("pre", "post")):
            window = [windows[role]["low"], windows[role]["high"]]
            for col, ax in enumerate(axes[row]):
                axis = col if mode == "three_plane_context" else 0
                index = centre[axis] if mode == "three_plane_context" else geometry["axial_context_indices"][col]
                _view(ax, pairs[role], axis, index, window, affine,
                      "real pre-op" if role == "pre" else "registered real post-op")
        fig.suptitle(f"{case} | fixed pre-core-centred views in historical frame\n{display_text}\n"
                     "Axial screen-up = anterior (+A), not superior (+S); no cavity ground truth", fontsize=12)
        rel = f"figures/{mode}.png"
        files[rel] = _save(fig, root, rel)
    rel = "figures/correspondence_coverage.png"
    files[rel] = _save(_coverage(root, shape, affine, case, display_text), root, rel)
    result = {"case": case, "files": dict(files), "planes": geometry, "windows": windows,
              "display_metadata": display_metadata,
              "module_sha256": file_sha256(__file__),
              "limitations": "Display only; fixed coordinates are not corresponding material landmarks"}
    path, _ = write_once_json(directory / "manifest.json", result)
    return dict(result, files={**files, path.relative_to(root).as_posix(): file_sha256(path)})


def _gallery_source(root, case):
    folder = root / "cases" / case / "source_in_frame"
    arrays, sequence = {}, {"pre": {}, "post": {}}
    paths = {}
    for role in ("pre", "post"):
        image_path, mask_path = folder / f"{role}_t1ce.nii.gz", folder / f"{role}_foreground.nii.gz"
        image, mask = nib.load(image_path), nib.load(mask_path)
        if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, atol=1e-6):
            raise ValueError("Gallery MRI/support geometry differs")
        arrays["frame_affine"] = arrays.get("frame_affine", image.affine)
        if not np.allclose(image.affine, arrays["frame_affine"], atol=1e-6):
            raise ValueError("Gallery pre/post geometry differs")
        sequence[role]["t1ce"] = (image.get_fdata(dtype=np.float32).transpose(2, 1, 0),
                                    mask.get_fdata(dtype=np.float32).transpose(2, 1, 0) > 0)
        paths.update({str(image_path.relative_to(root)): file_sha256(image_path),
                      str(mask_path.relative_to(root)): file_sha256(mask_path)})
    label_path = folder / "pre_label.nii.gz"
    label = nib.load(label_path)
    if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-6):
        raise ValueError("Gallery pre-core geometry differs")
    arrays["pre_label"] = np.asanyarray(label.dataobj).transpose(2, 1, 0)
    paths[str(label_path.relative_to(root))] = file_sha256(label_path)
    return arrays, sequence, paths


def render_cohort_gallery(run_root, case_summaries, output_subdir="gallery"):
    """Render every supplied alias in order, including visible failure slots."""
    root = Path(run_root)
    if not isinstance(output_subdir, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", output_subdir):
        raise ValueError("Gallery output must be a safe single child directory name")
    summaries = [({"case": item} if isinstance(item, str) else dict(item)) for item in case_summaries]
    cases = [s.get("case", s.get("alias")) for s in summaries]
    if (not cases or any(not isinstance(case, str) or not re.fullmatch(r"T\d{2}", case) for case in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError("Gallery needs unique deidentified case aliases")
    summaries = sorted(zip(cases, summaries, strict=True), key=lambda pair: pair[0])
    destination = root / output_subdir
    destination.mkdir(parents=True, exist_ok=False)
    files, pages, sources, displays = {}, [], {}, {}
    for start in range(0, len(summaries), 6):
        batch = summaries[start:start + 6]
        fig = Figure(figsize=(9, 3.6 * len(batch)), constrained_layout=True)
        axes = fig.subplots(len(batch), 2, squeeze=False)
        page = {"cases": [], "unavailable": {}}
        for row, (case, summary) in enumerate(batch):
            page["cases"].append(case)
            display_metadata, display_text = _side_display(summary)
            displays[case] = display_metadata
            try:
                arrays, sequence, source_hashes = _gallery_source(root, case)
                planes = case_planes(arrays["pre_label"], arrays["frame_affine"])
                z = planes["rounded_pre_core_centre_zyx"][0]
                sources.update(source_hashes)
                for col, role in enumerate(("pre", "post")):
                    image, support = sequence[role]["t1ce"]
                    subtitle = (f"proxy: {display_metadata['affected_side']}\n"
                                f"{display_metadata['stratum'].replace('_', ' ')}")
                    _view(axes[row, col], image, 0, z, foreground_window(image, support),
                          arrays["frame_affine"], f"{case} {role}", subtitle=subtitle)
                del arrays, sequence
            except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
                page["unavailable"][case] = f"{type(exc).__name__}: {exc}"
                for ax in axes[row]:
                    ax.text(.5, .5, f"{case}\n{display_text}\nSOURCE/FIGURE UNAVAILABLE\n"
                            f"{summary.get('status', 'technical failure')}",
                            transform=ax.transAxes, ha="center", va="center")
                    ax.set_axis_off()
        fig.suptitle("All attempted training cases | pre left, registered post right\n"
                     "Pre-core-centred axial; up = +A, not +S; independent foreground windows", fontsize=11)
        rel = f"{output_subdir}/cases_{start + 1:02d}_{start + len(batch):02d}.png"
        files[rel] = _save(fig, root, rel)
        page["path"] = rel
        pages.append(page)
    result = {"files": dict(files), "pages": pages, "attempted_cases": len(cases),
              "case_display_metadata": displays,
              "source_hashes": sources, "module_sha256": file_sha256(__file__),
              "selection": "all supplied aliases, sorted; technical failures retained as placeholders"}
    path, _ = write_once_json(destination / "manifest.json", result)
    return dict(result, files={**files, path.relative_to(root).as_posix(): file_sha256(path)})
