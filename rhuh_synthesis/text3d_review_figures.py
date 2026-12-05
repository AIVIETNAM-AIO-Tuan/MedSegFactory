"""Readable, aligned TEXT3D review figures from saved full-frame volumes.

This module renders observations and predictions; it does not generate MRI,
resample, change labels, select slices from outcomes, or define any metric.
All arrays are ZYX in the same declared XYZ-to-RAS-mm frame.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

_OUTPUT_ROWS = (("H11", "zero"), ("H12", "zero"),
                ("H11", "requested"), ("H12", "requested"))
_COLORS = {1: "cyan", 2: "lime", 3: "yellow"}
_ONTOLOGY = {1: "Cavity sinh (teacher yếu)",
             2: "Biến đổi tín hiệu quanh u (peritumoral signal alteration)",
             3: "rET sinh; hàng POST thật chỉ vẽ ID3 gốc"}


def _array_hash(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(str((array.dtype.str, array.shape)).encode() + array.tobytes()).hexdigest()


def _volume(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.ndim != 3:
        raise ValueError(f"{name} must share the full ZYX reference frame")
    return array


def _world(zyx, affine):
    return (affine[:3, :3] @ np.asarray(zyx, float)[::-1] + affine[:3, 3]).tolist()


def _row(name, image, *, mask=None, classes=(), validity=None, role, status="AVAILABLE"):
    return {"name": name, "image": image, "mask": mask, "classes": tuple(classes),
            "validity": validity, "role": role, "status": status}


def _rows(case, shape, *, raw=False):
    arrays, family = case["arrays"], case["family"]
    post = arrays.get("post_image")
    label = arrays.get("label")
    post_mask = None if label is None else _volume(label, shape, "Official POST label")
    rows = [
        _row("PRE thật — chưa fill", _volume(arrays["pre_image"], shape, "Real PRE"), role="REAL_PRE"),
        _row("POST thật — đã registration", None if post is None else _volume(post, shape, "Real POST"),
             mask=post_mask, classes=(3,), role="REAL_REGISTERED_POST",
             status="MISSING_REAL_POST" if post is None else "AVAILABLE"),
        _row("Khởi tạo từ PRE — đã fill K, chưa sinh", _volume(family.source, shape, "Filled initializer"),
             role="FILLED_PRE_INITIALIZER"),
    ]
    for arm, scenario in _OUTPUT_ROWS:
        unit = case.get("units", {}).get(arm, {}).get(scenario)
        kind = "raw sinh" if raw else "sinh cuối / composed"
        command = "dịch 0 mm" if scenario == "zero" else "lệnh requested"
        name = f"{arm} — {command} — {kind}"
        image = None if not isinstance(unit, dict) else unit.get("raw_image" if raw else "image")
        if image is None:
            rows.append(_row(name + " — NA", None, role="GENERATED_RAW" if raw else "GENERATED_COMPOSED",
                             status="MISSING_SAVED_RAW" if raw else "MISSING_OUTPUT"))
            continue
        image = _volume(image, shape, f"{arm}/{scenario} image")
        mask, validity = None, None
        if not raw:
            if unit.get("labels") is not None:
                mask = _volume(unit["labels"], shape, f"{arm}/{scenario} labels")
            if unit.get("validity") is not None:
                valid = _volume(unit["validity"], shape, f"{arm}/{scenario} validity")
                if not np.isin(valid, (0, 1)).all():
                    raise ValueError("Prediction validity must be binary")
                validity = valid.astype(bool, copy=False)
        rows.append(_row(name, image, mask=mask, classes=() if raw else (1, 2, 3), validity=validity,
                         role="GENERATED_RAW" if raw else "GENERATED_COMPOSED",
                         status="MISSING_MASK" if not raw and mask is None else "AVAILABLE"))
    return rows


def _plane(array, index, centres):
    z, y, x = centres
    if index == 0:
        return array[z, :, ::-1]
    if index == 1:
        return array[:, y, ::-1]
    return array[:, :, x]


def _draw(rows, path, *, alias, centres, world, spacing, overlay, raw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    aspects = (spacing[1] / spacing[2], spacing[0] / spacing[2], spacing[0] / spacing[1])
    planes = ("Axial", "Coronal", "Sagittal")
    cmap = plt.get_cmap("gray").with_extremes(bad="#343b46")
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 2.9 * len(rows)), facecolor="#10141b",
                             squeeze=False)
    try:
        for r, row in enumerate(rows):
            for column, plane in enumerate(planes):
                ax = axes[r, column]
                ax.set_facecolor("#343b46")
                ax.set_axis_off()
                ax.set_title(f"{row['name']}\n{plane}", color="white", fontsize=8)
                if row["image"] is None:
                    ax.text(.5, .5, "NA — không có dữ liệu\nKhông dùng bản copy thay thế", color="white",
                            transform=ax.transAxes, ha="center", va="center", fontsize=10)
                    continue
                image = _plane(row["image"], column, centres)
                ax.imshow(np.ma.masked_invalid(image), cmap=cmap, vmin=0., vmax=1.,
                          origin="lower", aspect=aspects[column], interpolation="nearest")
                if not np.isfinite(image).any():
                    ax.text(.5, .5, "NA — ngoài crop / dải sinh", color="white",
                            transform=ax.transAxes, ha="center", va="center")
                if overlay and row["mask"] is not None:
                    label = _plane(row["mask"], column, centres)
                    valid = (np.ones(label.shape, bool) if row["validity"] is None else
                             _plane(row["validity"], column, centres))
                    for cls in row["classes"]:
                        selected = (label == cls) & valid & np.isfinite(image)
                        if selected.any() and not selected.all():
                            ax.contour(selected, levels=[.5], colors=[_COLORS[cls]], linewidths=.7)
                elif overlay and row["status"] == "MISSING_MASK":
                    ax.text(.02, .02, "NA: thiếu mask sinh", color="orange", transform=ax.transAxes, fontsize=8)
        kind = "RAW riêng — không ghép / không overlay mask" if raw else (
            "COMPOSED cuối + mask sinh / ID3 POST gốc" if overlay else "MRI sạch — COMPOSED cuối")
        fig.suptitle(f"{alias} | {kind}\nMọi hàng cùng lát PRE ZYX {list(map(int, centres))}; "
                     f"giao điểm RAS mm [{world[0]:.2f}, {world[1]:.2f}, {world[2]:.2f}]",
                     color="white", fontsize=11, y=.996)
        note = ("Cột: axial / coronal / sagittal. Cửa sổ chung [0,1]; khoảng trống raw = dữ liệu chưa sinh.\n"
                "H11 không SDF; H12 có SDF. PRE và POST là ảnh thật; khởi tạo đã fill không phải PRE nguyên bản.\n"
                "Ảnh sinh là kịch bản giả định; chưa chứng minh outcome thật hoặc chất lượng lâm sàng.")
        fig.text(.5, .013, note, color="#d3dae6", fontsize=8, ha="center", va="bottom")
        if overlay:
            handles = [Line2D([0], [0], color=_COLORS[cls], lw=2, label=f"ID{cls}: {_ONTOLOGY[cls]}")
                       for cls in (1, 2, 3)]
            legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .047),
                                ncol=1, fontsize=8, facecolor="#1e2938", edgecolor="#64748b")
            for text in legend.get_texts():
                text.set_color("white")
        fig.tight_layout(rect=(0., .095 if overlay else .065, 1., .962))
        # File handles in exclusive mode prevent accidental replacement of prior figures.
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=110, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def render_case_comparison(case, output_dir):
    """Render aligned real-PRE/real-POST/initializer/generated comparisons.

    ``case`` is the saved-output loader's mapping described in the module
    docstring. Missing prediction units remain visibly NA. No array is modified.
    Existing target files are refused before any figure is written.
    """
    arrays, family = case["arrays"], case["family"]
    pre = np.asarray(arrays["pre_image"])
    if pre.ndim != 3 or not pre.size:
        raise ValueError("Real PRE must be a nonempty full ZYX volume")
    shape = pre.shape
    label = _volume(arrays["pre_label"], shape, "PRE label")
    core = np.isin(label, (1, 3))
    if not core.any():
        raise ValueError("A nonempty PRE core is required for the fixed slice localizer")
    affine = np.asarray(arrays["frame_affine"], float)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0., 0., 0., 1.])):
        raise ValueError("A finite XYZ-to-RAS-mm affine is required")
    spacing = np.asarray(getattr(family, "spacing", np.linalg.norm(affine[:3, :3], axis=0)[::-1]), float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Physical ZYX spacings must be positive")
    centre = np.argwhere(core).mean(0)
    indices = np.rint(centre).astype(int)
    world = _world(indices, affine)
    rows, raw_rows = _rows(case, shape), _rows(case, shape, raw=True)
    has_raw = any(row["image"] is not None for row in raw_rows[3:])
    folder = Path(output_dir).resolve()
    paths = {"clean": folder / "comparison_clean.png", "overlay": folder / "comparison_overlay.png",
             "raw": folder / "comparison_raw.png" if has_raw else None, "metadata": folder / "figures.json"}
    if any(path.exists() for path in paths.values() if path is not None):
        raise FileExistsError("Comparison artifacts already exist; use a new review output directory")
    folder.mkdir(parents=True, exist_ok=True)
    alias = str(case["alias"])
    _draw(rows, paths["clean"], alias=alias, centres=indices, world=world,
          spacing=spacing, overlay=False, raw=False)
    _draw(rows, paths["overlay"], alias=alias, centres=indices, world=world,
          spacing=spacing, overlay=True, raw=False)
    if has_raw:
        _draw(raw_rows, paths["raw"], alias=alias, centres=indices, world=world,
              spacing=spacing, overlay=False, raw=True)
    centres = {"pre_core_centroid_zyx": centre.tolist(), "pre_core_centroid_RAS_mm": _world(centre, affine),
               "slice_indices_zyx": indices.tolist(), "slice_intersection_RAS_mm": world}
    metadata = {"alias": alias, "files": {key: str(path) if path is not None else None for key, path in paths.items()},
                "centres": centres, "spacing_zyx_mm": spacing.tolist(), "window": [0., 1.],
                "view_convention": "origin=lower; axial=volume[z,:,::-1]; coronal=volume[:,y,::-1]; sagittal=volume[:,:,x]",
                "planes": "voxel-frame orthogonal planes; no implicit resampling",
                "rows": [{"name": row["name"], "role": row["role"], "status": row["status"],
                          "overlay_classes": list(row["classes"]),
                          "image_sha256": _array_hash(row["image"]) if row["image"] is not None else None}
                         for row in rows],
                "class_names": {str(key): value for key, value in _ONTOLOGY.items()},
                "claims": "Saved-output visualization only; no new generation, metrics or clinical validation."}
    metadata["png_sha256"] = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                              for key, path in paths.items() if key != "metadata" and path is not None}
    with paths["metadata"].open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return metadata
