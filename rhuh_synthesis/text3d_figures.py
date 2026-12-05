"""Physical-plane geometry displays and portable delivery; no model inference."""
import base64
import html
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.ndimage import map_coordinates


def geometry_figure(path, arrays, family, names):
    """Same RAS planes for all commands; source PRE MRI, never a generated MRI."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    affine = np.asarray(arrays["frame_affine"], float)
    points = np.argwhere(family.core)[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]
    centre = points.mean(0)
    low, high = points.min(0) - 30., points.max(0) + 30.
    inverse = np.linalg.inv(affine)
    fig = Figure(figsize=(11, 3 * len(names)))
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(names), 3, squeeze=False)
    for row, name in enumerate(names):
        condition = family.conditions[name]
        for col, (label, normal, horizontal, vertical) in enumerate(
                (("axial", 2, 0, 1), ("coronal", 1, 0, 2), ("sagittal", 0, 1, 2))):
            hs = np.arange(low[horizontal], high[horizontal] + 1.)
            vs = np.arange(low[vertical], high[vertical] + 1.)
            if horizontal == 0:
                hs = hs[::-1]  # R is screen-left, explicitly in world coordinates.
            h, v = np.meshgrid(hs, vs)
            world = np.empty(h.shape + (3,))
            world[..., horizontal], world[..., vertical] = h, v
            world[..., normal] = centre[normal]
            xyz = world @ inverse[:3, :3].T + inverse[:3, 3]
            coordinates = np.moveaxis(xyz[..., ::-1], -1, 0)
            sample = lambda values, order, coordinates=coordinates: map_coordinates(
                np.asarray(values, np.float32), coordinates, order=order, mode="constant", cval=0., prefilter=False)
            ax = axes[row, col]
            image = map_coordinates(np.asarray(arrays["pre_image"], np.float32), coordinates,
                                    order=1, mode="constant", cval=np.nan, prefilter=False)
            ax.set_facecolor("#808080")
            ax.imshow(np.ma.masked_invalid(image), cmap="gray", origin="lower", vmin=0, vmax=1)
            for mask, colour in ((family.core, "cyan"), (condition.R_raw, "magenta"),
                                 (condition.R_valid, "lime")):
                plane = sample(mask, 0)
                if plane.any() and not plane.all():
                    ax.contour(plane, levels=[.5], colors=[colour], linewidths=.65)
            ax.set_title(f"{name} | {label} | {'XYZ'[normal]}={centre[normal]:.1f} mm\n"
                         f"eligible={condition.record['valid']}", fontsize=9)
            ax.set_axis_off()
    fig.suptitle(f"{Path(path).parent.name} | PRE MRI + hypothetical regions (NOT generated POST)\n"
                 "cyan: original core | magenta: raw R | green: valid R | gray: outside source frame", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(path, dpi=115)


def package_report(output):
    """Rebuild delivery only while a fresh CPU run is in progress; relative and embedded images."""
    folder = Path(output)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    rows = []
    for alias, row in report["cases"].items():
        path = folder / "cases" / alias / "geometry.png"
        picture = ""
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            picture = f'<img style="max-width:100%" src="data:image/png;base64,{encoded}">'
        rows.append(f"<h2>{html.escape(alias)} — {html.escape(row['status'])}</h2>" + picture)
    payload = ("<!doctype html><meta charset='utf-8'><title>TEXT3D CPU audit</title>"
               "<h1>Text → vector → SDF: kiểm tra hình học</h1>"
               "<p>Ảnh nền là PRE thật. Đường viền là vùng can thiệp giả định, không phải cavity GT "
               "hoặc kết quả MRI hậu phẫu sinh. Training/model sampling chưa chạy.</p>"
               "<pre>" + html.escape(json.dumps(report["readiness"], indent=2, ensure_ascii=False)) +
               "</pre>" + "".join(rows))
    (folder / "gallery_standalone.html").write_text(payload, encoding="utf-8")
    with ZipFile(folder / "review_images.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(folder.glob("cases/*/geometry.png")):
            archive.write(path, path.relative_to(folder).as_posix())
        for name in ("report.json", "geometry.csv", "pairs.csv", "targets.csv", "README_vi.md"):
            if (folder / name).exists():
                archive.write(folder / name, name)
    return {"gallery": str(folder / "gallery_standalone.html"), "zip": str(folder / "review_images.zip")}


def show_case(output, alias="T01"):
    """Notebook presentation only; reads the saved PNG, never recomputes geometry."""
    from IPython.display import Image, display

    if not alias.startswith("T") or not alias[1:].isdigit():
        raise ValueError("Use the TRAIN alias, e.g. T01")
    path = Path(output) / "cases" / alias / "geometry.png"
    display(Image(filename=str(path)))
