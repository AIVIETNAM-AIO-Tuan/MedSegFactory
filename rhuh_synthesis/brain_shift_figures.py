"""Fixed-coordinate, researcher-only figures for the local mismatch audit.

The source foreground is preprocessing support, never an expert brain contour.
Vectors are exploratory image correspondences, never measured clinical shift.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

CHANNELS = ("t1", "t1ce", "t2", "flair")
PLANES = ("axial", "coronal", "sagittal")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _array_hash(value):
    array = np.ascontiguousarray(value)
    header = _json({"shape": array.shape, "dtype": str(array.dtype)}).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _geometry(arrays):
    shape = np.asarray(arrays["pre_image"]).shape
    affine = np.asarray(arrays["frame_affine"], dtype=float)
    if len(shape) != 3 or affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected finite common-frame affine and ZYX volumes")
    spacing_xyz = np.diag(affine[:3, :3])
    if (spacing_xyz <= 0).any() or not np.allclose(affine[:3, :3], np.diag(spacing_xyz), atol=1e-6):
        raise ValueError("Figure display requires an axis-aligned positive RAS frame")
    for name in ("post_image", "pre_label", "label", "pre_foreground", "post_foreground", "post_support"):
        if np.asarray(arrays[name]).shape != shape:
            raise ValueError("All audit arrays must share the common ZYX frame")
    return shape, affine, spacing_xyz[::-1]


def _source_core(arrays):
    label = np.asarray(arrays["pre_label"])
    core = (label == 1) | (label == 3)
    if not core.any():
        raise ValueError("Fixed planes require a nonempty preoperative core")
    return core


def _plane(volume, axis, index):
    plane = np.take(volume, int(index), axis=axis)
    return plane[:, ::-1] if axis < 2 else plane


def _project(point_zyx, axis, shape):
    z, y, x = np.asarray(point_zyx, dtype=float)
    return ((shape[2] - 1 - x, y), (shape[2] - 1 - x, z), (y, z))[axis]


def _project_vector(vector_ras_mm, axis, affine):
    dx, dy, dz = np.linalg.solve(np.asarray(affine)[:3, :3], np.asarray(vector_ras_mm, dtype=float))
    return ((-dx, dy), (-dx, dz), (dy, dz))[axis]


def _window(image, foreground):
    values = np.asarray(image)[np.asarray(foreground, dtype=bool)]
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Raw display requires finite nonempty foreground support")
    low, high = float(values.min()), float(values.max())
    if low == high:
        high = float(np.nextafter(high, np.inf))
    return [low, high]


def _limits(bounds, axis, shape):
    lo, hi = bounds
    if axis == 0:
        return (shape[2] - hi[2] - .5, shape[2] - lo[2] - .5), (lo[1] - .5, hi[1] - .5)
    if axis == 1:
        return (shape[2] - hi[2] - .5, shape[2] - lo[2] - .5), (lo[0] - .5, hi[0] - .5)
    return (lo[1] - .5, hi[1] - .5), (lo[0] - .5, hi[0] - .5)


def _view(ax, image, axis, index, window, spacing, bounds, *, contours=()):
    shape = image.shape
    aspect = (spacing[1] / spacing[2], spacing[0] / spacing[2], spacing[0] / spacing[1])[axis]
    ax.imshow(_plane(image, axis, index), origin="lower", cmap="gray", vmin=window[0], vmax=window[1],
              interpolation="nearest", aspect=aspect)
    for mask, color in contours:
        plane = _plane(mask, axis, index)
        if plane.any() and not plane.all():
            ax.contour(plane.astype(float), levels=[.5], colors=[color], linewidths=.55)
    xlim, ylim = _limits(bounds, axis, shape)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_axis_off()


def _save(root, name, identity, draw, metadata):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(root) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".png")
    receipt = path.with_suffix(".json")
    provenance = {"inputs_sha256": hashlib.sha256(_json(identity).encode()).hexdigest(), **metadata}
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in provenance.items()) or _digest(path) != previous["figure_sha256"]:
            raise ValueError("Completed brain-shift figure differs from its inputs")
        return path.relative_to(root).as_posix()
    figure = draw(plt)
    temporary = path.with_name(path.stem + ".partial.png")
    try:
        figure.savefig(temporary, dpi=130)
    finally:
        plt.close(figure)
    if path.exists():
        if _digest(path) != _digest(temporary):
            raise FileExistsError("Unconfirmed brain-shift figure already differs")
        temporary.unlink()
    else:
        temporary.replace(path)
    record = {**provenance, "figure_sha256": _digest(path)}
    receipt.write_text(_json(record) + "\n", encoding="utf-8")
    return path.relative_to(root).as_posix()


def render_audit(root, arrays, sequences, result, cfg):
    """Render immutable fixed-plane/patch controls; return root-relative PNGs.

    ``sequences`` contains full-range intensities already reconstructed in the
    historical export frame. Native DICOM transforms are deliberately absent.
    """
    root = Path(root)
    shape, affine, spacing = _geometry(arrays)
    core = _source_core(arrays)
    coordinates = np.argwhere(core)
    centre = np.rint(coordinates.mean(axis=0)).astype(int)
    whole = (np.zeros(3, dtype=int), np.asarray(shape, dtype=int))
    margin = np.ceil(20 / spacing).astype(int)
    zoom = (np.maximum(coordinates.min(axis=0) - margin, 0),
            np.minimum(coordinates.max(axis=0) + margin + 1, shape))
    z_offsets = [int(np.clip(centre[0] + np.rint(mm / spacing[0]), 0, shape[0] - 1)) for mm in (-8, 0, 8)]
    windows, raw, source_hashes = {}, {}, {}
    for visit in ("pre", "post"):
        for channel in CHANNELS:
            image, support = sequences[visit][channel]
            image, support = np.asarray(image), np.asarray(support, dtype=bool)
            if image.shape != shape or support.shape != shape or not np.isfinite(image).all():
                raise ValueError("Raw sequences must be finite and share the exported common frame")
            key = f"{visit}_{channel}"
            raw[key] = image
            windows[key] = _window(image, support)
            source_hashes[key] = {"image": _array_hash(image), "foreground": _array_hash(support)}
    primary = result.get("primary", {})
    rows = primary.get("analysis", {}).get("rows", primary.get("matching", {}).get("rows", []))
    identity = {"arrays": {key: _array_hash(value) for key, value in arrays.items()},
                "sequences": source_hashes, "rows": rows, "config": cfg,
                "figure_code_sha256_utf8_lf": hashlib.sha256(
                    Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    metadata = {"centre_zyx": centre.tolist(), "axial_indices": z_offsets,
                "spacing_zyx_mm": spacing.tolist(), "affine_ras": affine.tolist(), "windows": windows,
                "export_window": [0, 1], "zoom_bounds_zyx": [v.tolist() for v in zoom],
                "orientation": "RAS; radiological axial/coronal; sagittal P-to-A left-to-right",
                "interpretation": "Researcher-only image correspondence; foreground is source support; no clinical shift measurement",
                "within_visit_alignment": "Matching numeric grids do not establish anatomical alignment of modalities"}
    contours = ((arrays["pre_foreground"], "#33ccff"), (arrays["post_foreground"], "#ff9900"),
                (arrays["post_support"], "#dd55dd"))
    mixed = [("Export pre T1ce", arrays["pre_image"], [0, 1]),
             ("Export registered post T1ce", arrays["post_image"], [0, 1]),
             ("Full-range pre T1ce", raw["pre_t1ce"], windows["pre_t1ce"]),
             ("Full-range registered post T1ce", raw["post_t1ce"], windows["post_t1ce"])]
    multimodal = [(f"Full-range {visit} {channel}", raw[f"{visit}_{channel}"], windows[f"{visit}_{channel}"])
                  for channel in CHANNELS for visit in ("pre", "post")]

    def grid(items, bounds, axial=False):
        def draw(plt):
            fig, axes = plt.subplots(len(items), 3, figsize=(12, 2.7 * len(items)), squeeze=False)
            for row, (title, image, window) in enumerate(items):
                for column in range(3):
                    axis, index = (0, z_offsets[column]) if axial else (column, centre[column])
                    _view(axes[row, column], image, axis, index, window, spacing, bounds, contours=contours)
                    axes[row, column].set_title(f"{title}\n{PLANES[axis]} index {index}; window [{window[0]:.4g}, {window[1]:.4g}]", fontsize=8)
            fig.suptitle(f"{cfg.get('target', 'Source')} | fixed source coordinates; R screen-left axial/coronal")
            fig.text(.5, .009, "Cyan: pre foreground; orange: post foreground; magenta: post FOV support. "
                     "Support boundaries are not expert anatomy. Raw windows use the entire foreground range.", ha="center", fontsize=7)
            fig.tight_layout(rect=(0, .025, 1, .965))
            return fig
        return draw

    figures = []
    for name, items, bounds, axial in (("export_vs_raw_whole", mixed, whole, False),
                                       ("export_vs_raw_zoom", mixed, zoom, False),
                                       ("axial_context_zoom", mixed, zoom, True),
                                       ("multimodal_whole", multimodal, whole, False),
                                       ("multimodal_zoom", multimodal, zoom, False)):
        figures.append(_save(root, name, identity, grid(items, bounds, axial), metadata))

    def quiver(plt):
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False)
        plotted = [0, 0, 0]
        for row, visit in enumerate(("pre", "post")):
            for axis in range(3):
                ax = axes[row, axis]
                _view(ax, raw[f"{visit}_t1ce"], axis, centre[axis], windows[f"{visit}_t1ce"], spacing, whole,
                      contours=contours)
                for index, match in enumerate(rows):
                    vector = match.get("rigid_residual_ras_mm", match.get("residual_rigid_ras_mm"))
                    if vector is None:
                        continue
                    point = np.asarray(match["p_zyx"], dtype=float)
                    if abs(point[axis] - centre[axis]) * spacing[axis] > 3:
                        continue
                    x, y = _project(point, axis, shape)
                    u, v = _project_vector(vector, axis, affine)
                    color = "#66ff66" if match.get("region") == "near" else "#ffff55"
                    ax.quiver(x, y, u, v, color=color, angles="xy", scale_units="xy", scale=1,
                              width=.004, minlength=0)
                    ax.annotate(f"M{index + 1:03d}", (x, y), color=color, fontsize=5)
                    if row == 0:
                        plotted[axis] += 1
                horizontal_mm_per_pixel = spacing[2] if axis < 2 else spacing[1]
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                sx, sy = x0 + .07 * (x1 - x0), y0 + .08 * (y1 - y0)
                ax.annotate("", xy=(sx + 2 / horizontal_mm_per_pixel, sy), xytext=(sx, sy),
                            arrowprops={"arrowstyle": "->", "color": "white", "lw": 1})
                ax.text(sx, sy + .035 * (y1 - y0), "2 mm; no magnification", color="white", fontsize=6)
                ax.set_title(f"{visit} T1ce | {PLANES[axis]} index {centre[axis]}", fontsize=9)
        fig.suptitle("Residual after FAR rigid fit: source-to-target R/A/S vectors, true pixel scale")
        fig.text(.5, .015, "Green near; yellow far. Only source anchors within 3 mm of each plane are projected. "
                 "IDs follow accepted-row order. Arrows are projected image correspondences, not tissue landmarks.\n"
                 f"Projected counts axial/coronal/sagittal: {plotted}. Empty panels do not imply zero displacement.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .055, 1, .96))
        return fig

    figures.append(_save(root, "residual_rigid_vectors", identity, quiver, metadata))
    near = [(index, row) for index, row in enumerate(rows) if row.get("region") == "near"][:12]
    patch_half = int(cfg["matching"]["patch_voxels"]) // 2

    def patch_grid(batch):
        def draw(plt):
            fig, axes = plt.subplots(max(1, len(batch)), 6, figsize=(15, 2.5 * max(1, len(batch))), squeeze=False)
            if not batch:
                for ax in axes.ravel():
                    ax.set_axis_off()
                axes[0, 0].text(0, .5, "No accepted near correspondence", transform=axes[0, 0].transAxes)
            for row, (match_index, match) in enumerate(batch):
                for visit_index, (visit, key) in enumerate((("pre", "p_zyx"), ("post", "q_zyx"))):
                    point = np.rint(match[key]).astype(int)
                    bounds = (np.maximum(point - patch_half, 0), np.minimum(point + patch_half + 1, shape))
                    for axis in range(3):
                        ax = axes[row, visit_index * 3 + axis]
                        _view(ax, raw[f"{visit}_t1ce"], axis, point[axis], windows[f"{visit}_t1ce"], spacing, bounds)
                        ax.set_title(f"M{match_index + 1:03d} {visit} {PLANES[axis]}\n"
                                     f"index {point[axis]}; 3D NCC={float(match['ncc']):.3f}", fontsize=8)
            fig.suptitle("First 12 accepted near matches in frozen order; source and matched target patches")
            fig.text(.5, .015, "Full source-volume foreground window per visit; NCC is the 3D matching score. "
                     "Review intact structure correspondence; labels are not correspondence ground truth.", ha="center", fontsize=8)
            fig.tight_layout(rect=(0, .035, 1, .95))
            return fig
        return draw

    for start in range(0, max(1, len(near)), 4):
        figures.append(_save(root, f"near_patches_{start // 4 + 1:02d}", identity,
                             patch_grid(near[start:start + 4]), metadata))
    return figures
