"""Figures, tables and the HTML report of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (CPU, matplotlib).

Image galleries (card §15) keep fixed columns per case, chosen from PRE before any output: three
planes through the rounded PRE-core centroid, then axial planes at the PRE-core z quantiles. One
[0, 1] window for images and one [0, 0.3] window for absolute errors (brighter = larger, values
above saturate); NaN (outside the generated slab, the crop or a validity mask) has its own colour.
Every row caption names the arm, initializer, anchor, seed, start t, steps, CFG, condition and the
track: a row that used post-operative information says TRAIN_DIAGNOSTIC_ORACLE, never PRE-only.

Charts use hue only for a two-way identity (pilots, FILL/ORACLE tracks or the P4-C/P4-D groups:
the pair passes the all-pairs colour-vision check on a white surface); members of a group differ by
marker and dash. Each chart comes with a legend and a table. No figure or label here is a research
decision: the researcher writes the memo.
"""
import base64
import html
import json
import math
import textwrap
from pathlib import Path

import numpy as np

from . import generator_diagnosis_r2_decision as DE
from . import generator_diagnosis_r2_launch as L
from . import generator_diagnosis_r2_plan as PL
from . import generator_diagnostics_report as REP1
from . import text3d_review as R
from .text3d_review_figures import _plane

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FLOOR_FILL = "#dcdcdc"
BAD = REP1.BAD
PANEL_IN = 2.5
GALLERY_DPI = 100
CHART_DPI = 110
MAX_UNITS_PER_GALLERY = 5

INIT_TEXT = {"FILL": "khởi tạo PRE-fill", "ORACLE": "khởi tạo ORACLE (POST trong O)",
             "ORACLE_SMALL": "khởi tạo ORACLE trong O_small"}
ANCHOR_TEXT = {"PRE": "neo PRE ngoài vùng sửa", "POST_VALID": "neo POST ngoài vùng sửa (oracle)",
               "RELEASE": "thả neo (RELEASE)"}
ANCHOR_DASH = {"PRE": "-", "POST_VALID": "--", "RELEASE": ":"}
CONDITION_TEXT = {"TRAIN_OBSERVED": "SDF TRAIN_OBSERVED (lấy từ POST)",
                  "DEPLOYED_ZERO": "SDF kịch bản zero (PRE-only)"}
INTERVENTION_TEXT = {"C1": "prompt rỗng", "C2": "đảo cờ rET trong prompt", "C3": "SDF = 0",
                     "C4": "SDF dời +10 mm (RAS +X)", "C5": "ảnh + mask PRE của donor",
                     "C6": "ảnh PRE của donor", "C7": "mask PRE của donor"}
CELL_TEXT = {"F-P": "trong E: PRE-fill · ngoài E: PRE", "O-P": "trong E: POST (oracle) · ngoài E: PRE",
             "F-O": "trong E: PRE-fill · ngoài E: POST (oracle)", "O-O": "trong E: POST · ngoài E: POST (oracle)"}
VIEW_TEXT = {"raw": "RAW (output sampler, chưa ghép)", "composed": "COMPOSED (ghép: ngoài F giữ nguồn)"}
KIND_TEXT = {DE.DEPLOYABLE: "deployable", DE.MECHANISM: "cơ chế oracle", DE.OOD: "OOD/trái chiều",
             "NOT_ELIGIBLE": "không đủ điều kiện"}
REFERENCE_TEXT = {
    "PRE": "PRE thật (đầu vào)",
    "P0": "POST thật trên lưới export — chỉ để tham khảo (thông tin hậu phẫu)",
    "V0": "V0 = VAE(POST) mean → decode: đích so sánh của mọi số đo",
    "V1": "V1 = VAE(POST) posterior sample cố định → decode: đích train của P4",
    "F0": "F0 = PRE-fill: khởi tạo, chưa sinh",
    "FV0": "FV0 = VAE(F0) → decode: fill no-op, không UNet",
    "Q0": "Q0 = decode khởi tạo ORACLE (POST trong O, PRE-fill ngoài), không UNet",
    "regions": "Vùng đo r2 trên PRE (cố định trước output)",
    "f_small": "F_small trong F gốc (P3-F)",
}
OVERLAYS = {"regions": (("C: lõi PRE có POST hợp lệ", BLUE), ("F_O còn lại: fill-ramp có POST hợp lệ", ORANGE),
                        ("G_O: G (initializer giữ PRE) có POST hợp lệ", AQUA)),
            "f_small": (("F_small: vùng sửa nhỏ", BLUE), ("phần F gốc bỏ khỏi F_small", ORANGE))}
P1_METRICS = (("latent", "C", "x0_mse_vs_V0", "x0-MSE latent so zP · C"),
              ("latent", "G_O", "x0_mse_vs_V0", "x0-MSE latent so zP · G_O"),
              ("latent", "Eband_0-3mm", "x0_mse_vs_V0", "x0-MSE latent · dải 0–3 mm quanh biên E"),
              ("latent", "outside_F", "x0_mse_vs_V0", "x0-MSE latent · ngoài F"),
              ("image", "C", "mae", "MAE ảnh decode so V0 · C"),
              ("image", "G_O", "mae", "MAE ảnh decode so V0 · G_O"),
              ("image", "C", "grad_yx_err_total", "lỗi gradient trong mặt cắt · C"))
P1_EFFECTS = (("initializer_O-P_minus_F-P", "khởi tạo: O-P − F-P"),
              ("outside_after_oracle_O-O_minus_O-P", "POST ngoài E sau ORACLE: O-O − O-P"),
              ("outside_after_fill_F-O_minus_F-P", "POST ngoài E sau FILL: F-O − F-P"),
              ("interaction", "tương tác: (O-O − O-P) − (F-O − F-P)"))
P1_MARKERS = {("AR", 501): ("o", False, "AR ρ 0.9 · t 501"), ("AR", 301): ("s", False, "AR ρ 0.9 · t 301"),
              ("iid", 501): ("o", True, "iid · t 501 (rỗng)")}
ARM_STYLE = {"T0": ("-", "o"), "T1": ("--", "s"), "T2": (":", "^"), "T3": ("-.", "D"),
             "U0": ("-", "o"), "U1": ("--", "s")}
ARM_TEXT = {"T0": "T0: loss parent", "T1": "T1: loss cân bằng ROI", "T2": "T2: nửa lượt bốc ở lát lõi",
            "T3": "T3: nửa timestep U[101, 501]", "U0": "U0: loss trên O, ngữ cảnh nhiễu POST",
            "U1": "U1: loss trên O, ngoài vùng sửa PRE-fill"}
PARTITION_COLOURS = (("core", "lõi", BLUE), ("G", "G", ORANGE), ("rest", "phần còn lại", AQUA))
PHASE_HEADINGS = {"P0": "P0 — kiểm kỹ thuật, vùng đo và cohort (trước mọi output)",
                  "P1": "P1 — forward một bước: initializer × ngữ cảnh ngoài vùng sửa, can thiệp điều kiện",
                  "P2": "P2 — trajectory đủ: initializer × neo, floor số học (seed 11)",
                  "P3": "P3 — các nút phụ có trần: t, schedule, ρ, CFG, z-TV, F_small, can thiệp đã chọn",
                  "P4": "P4 — chẩn đoán khả năng học (TRAIN, số update có trần)",
                  "P5": "P5 — khóa một hướng, seed 22/33, bridge PRE-only và replication 6 ca",
                  "P6": "P6 — cause ledger, bản nháp quyết định, ngân sách"}
UNKNOWN = (
    "P1–P4 đọc trên hai pilot TRAIN (T16, T15): mô tả, không có CI, không tổng quát hóa.",
    ("ORACLE, POST_VALID và TRAIN_OBSERVED dùng thông tin hậu phẫu: chẩn đoán TRAIN. Chỉ FILL + neo PRE/RELEASE + "
     "DEPLOYED_ZERO là track PRE-only; POST ở track này chỉ là tham chiếu mô tả."),
    ("Floor số học = 5 × |replay1 − replay2| cùng input/seed/dtype: không phải biến thiên theo seed. Seed 22/33 chỉ mở "
     "sau khi khóa candidate; nhánh học (T/U) dùng floor replay I12 làm proxy."),
    ("P4 restart từ I12 bước 500 trên 18 ca adaptation (gồm hai pilot): T0 đổi cùng lúc cohort 24→18, optimizer mới và "
     "+500 update, không phải phép 'thêm bước' thuần. Tuple đánh giá cố định là lát TRAIN đã vào lượt update."),
    "Replication 6 ca xác nhận: CI bootstrap theo bệnh nhân là mô tả (n ≤ 6); K1/I12 đã thấy cả 24 ca trước r2.",
    "Không có ground truth khoang; độ khớp POST là phục hồi đích, không chứng minh realism PRE-only hay giá trị lâm sàng.",
    ("Nhãn ở báo cáo là nhãn sàng lọc kỹ thuật theo ngưỡng đã khóa; decision memo ≤ 2 trang (một hướng chính, một dự "
     "phòng, nhánh dừng) do researcher viết."),
)


# ------------------------------------------------------------------------------------------------ planes ----

def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def geometry_of(case):
    """Fixed figure positions of one case (PRE-core centroid and axial levels; spacing ZYX mm)."""
    return {"centres": [int(v) for v in case.centres], "levels_z": [int(v) for v in case.levels_z],
            "spacing": [float(v) for v in case.family.spacing],
            "world": [round(float(v), 1) for v in getattr(case, "world", [])]}


def _columns(geometry):
    z, y, x = geometry["centres"]
    heads = [f"Axial z={z} · tâm lõi PRE", f"Coronal y={y}", f"Sagittal x={x}"]
    heads += [f"Axial z={level} · mức lõi PRE" for level in geometry["levels_z"]]
    return heads, [0, 1, 2] + [0] * len(geometry["levels_z"])


def planes_of(volume, geometry, dtype=np.float16):
    """The fixed 2D planes of a full-frame ZYX volume (column order of ``_columns``); None stays None."""
    if volume is None:
        return None
    volume = np.asarray(volume)
    planes = [_plane(volume, index, tuple(geometry["centres"])) for index in range(3)]
    planes += [volume[int(level), :, ::-1] for level in geometry["levels_z"]]
    return [np.array(plane, dtype=dtype) for plane in planes]


def _overlay_labels(case):
    regions = case.r2.regions
    labels = np.zeros(case.family.core.shape, np.uint8)
    labels[regions["F_O"]] = 2
    labels[regions["G_O"]] = 3
    labels[regions["C"]] = 1
    small = np.zeros(case.family.core.shape, np.uint8)
    small[np.asarray(regions["F"], bool)] = 2
    small[np.asarray(case.r2.F_small, bool)] = 1
    return labels, small


def reference_planes(case):
    """P0 reference planes of one case: PRE, POST, the fill no-op, VAE targets, Q0 and the ROI overlays."""
    geometry = geometry_of(case)
    frames = case.r2.frames or {}
    out = {name: planes_of(frames.get(name), geometry) for name in ("P0", "V0", "V1", "FV0", "Q0")}
    labels, small = _overlay_labels(case)
    out.update(PRE=planes_of(case.arrays["pre_image"], geometry), F0=planes_of(case.family.source, geometry),
               regions=planes_of(labels, geometry, np.uint8), f_small=planes_of(small, geometry, np.uint8),
               geometry=geometry, oracle_status=(getattr(case, "oracle_record", None) or {}).get("status"))
    return out


def unit_planes(case, decoded):
    """Planes of one decoded trajectory unit: RAW, COMPOSED and any x0 snapshots (float16, no volume kept)."""
    family, geometry = case.family, geometry_of(case)
    composed = np.array(family.source, np.float32, copy=True)
    composed[family.zs] = decoded["composed"]
    snapshots = {int(step): {"timestep": int(snap["timestep"]),
                             "planes": planes_of(REP1.frame_of(snap["raw"], family), geometry)}
                 for step, snap in (decoded.get("snapshots") or {}).items()}
    return {"raw": planes_of(REP1.frame_of(decoded["raw"], family), geometry),
            "composed": planes_of(composed, geometry), "snapshots": snapshots}


def _read_nifti(path, validity=None):
    import nibabel as nib

    volume = np.transpose(np.asarray(nib.load(str(path)).dataobj, np.float32), (2, 1, 0)).copy()
    if validity is not None and Path(validity).is_file():
        mask = np.transpose(np.asarray(nib.load(str(validity)).dataobj), (2, 1, 0)) > 0
        volume[~mask] = np.nan
    return volume


def _unit_planes(state, key, geometry):
    """Planes of a unit from memory, else from its NIfTI on this VM (kernel restart); else None + reason."""
    if key in state.planes:
        return state.planes[key], ""
    record = state.units.get(key)
    if record is None:
        return None, "chưa chạy"
    if record.get("status") != "COMPLETE":
        why = record.get("na_reason") or record.get("error") or ""
        return None, f"{record.get('status')}: {why}"[:220]
    files = record.get("nifti") or {}
    local = {view: state.output / files[view] for view in ("raw", "composed") if files.get(view)}
    if len(local) < 2 or not all(path.is_file() for path in local.values()):
        return None, "ảnh ở phiên trước: NIfTI trên Drive (nifti/<phase>/<ca>/<unit>/), hình này không tải lại"
    planes = {view: planes_of(_read_nifti(path, files.get(f"{view}_validity") and
                                          state.output / files[f"{view}_validity"]), geometry)
              for view, path in local.items()}
    planes["snapshots"] = {}
    for step, entry in (files.get("snapshots") or {}).items():
        path = state.output / entry["path"]
        if path.is_file():
            planes["snapshots"][int(step)] = {"timestep": entry.get("timestep"), "planes": planes_of(
                _read_nifti(path, entry.get("validity") and state.output / entry["validity"]), geometry)}
    state.planes[key] = planes
    return planes, ""


def _difference(a, b):
    if a is None or b is None:
        return None
    return [np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32)) for x, y in zip(a, b)]


# ------------------------------------------------------------------------------------------- image grids ----

def _row(caption, planes, kind="image", reason="không có dữ liệu", overlay=None):
    return {"caption": caption, "planes": planes, "kind": kind, "reason": reason, "overlay": overlay}


def _windows(state):
    figures = state.cfg["figures"]
    return tuple(figures["window"]), tuple(figures["error_window"])


def render_grid(path, rows, *, heads, kinds, spacing, title, note="", window=(0.0, 1.0), error_window=(0.0, 0.3)):
    """One gallery PNG: a caption strip above each row of fixed planes; never overwrites a file.

    ``rows``: dicts from ``_row``. ``kind`` is ``image`` (gray, ``window``), ``error`` (magma, ``error_window``)
    or ``regions`` (``planes`` = (background planes, label planes); ``overlay`` names the label colours).
    """
    plt = _pyplot()
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.patches import Patch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = len(heads)
    aspects = {0: spacing[1] / spacing[2], 1: spacing[0] / spacing[2], 2: spacing[0] / spacing[1]}
    width = PANEL_IN * columns + 0.4
    wrap = max(50, int(width * 72 / (9 * 0.55)))
    captions = [textwrap.wrap(row["caption"], wrap)[:3] or [""] for row in rows]
    caption_in = [0.14 + 0.16 * len(lines) for lines in captions]
    note_lines = [part for line in note.split("\n") for part in (textwrap.wrap(line, wrap + 25) or [""])] if note else []
    top_in, header_in = 0.62, 0.34
    footer_in = 0.95 + 0.16 * len(note_lines)
    height = top_in + header_in + sum(caption_in) + PANEL_IN * len(rows) + footer_in
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    ratios = [header_in] + [value for pair in zip(caption_in, [PANEL_IN] * len(rows)) for value in pair]
    grid = fig.add_gridspec(len(ratios), columns, height_ratios=ratios, left=0.2 / width, right=1 - 0.2 / width,
                            top=1 - top_in / height, bottom=footer_in / height, hspace=0.0, wspace=0.04)
    gray = plt.get_cmap("gray").with_extremes(bad=BAD)
    magma = plt.get_cmap("magma").with_extremes(bad=BAD)
    legends = {}
    try:
        fig.text(0.2 / width, 1 - 0.16 / height, "\n".join(textwrap.wrap(title, wrap - 10)[:2]), ha="left",
                 va="top", fontsize=12, color=INK, weight="bold")
        for column, head in enumerate(heads):
            ax = fig.add_subplot(grid[0, column])
            ax.set_axis_off()
            ax.text(0.5, 0.15, head, ha="center", va="bottom", fontsize=9, color=INK2, transform=ax.transAxes)
        for index, row in enumerate(rows):
            strip = fig.add_subplot(grid[1 + 2 * index, :])
            strip.set_axis_off()
            strip.text(0.0, 0.1, "\n".join(captions[index]), ha="left", va="bottom", fontsize=9, color=INK,
                       transform=strip.transAxes)
            planes = row["planes"]
            for column in range(columns):
                ax = fig.add_subplot(grid[2 + 2 * index, column])
                ax.set_axis_off()
                if planes is None:
                    if column == 0:
                        ax.text(0.02, 0.5, textwrap.fill("NA — " + str(row["reason"]), 34), ha="left", va="center",
                                fontsize=8, color=INK2, transform=ax.transAxes)
                    continue
                aspect = aspects[kinds[column]]
                if row["kind"] == "regions":
                    background, labels = planes
                    entries = OVERLAYS[row["overlay"]]
                    colours = [colour for _, colour in entries]
                    ax.imshow(np.ma.masked_invalid(np.asarray(background[column], np.float32)), origin="lower",
                              cmap=gray, vmin=window[0], vmax=window[1], aspect=aspect, interpolation="nearest")
                    ax.imshow(np.ma.masked_equal(labels[column], 0), origin="lower", cmap=ListedColormap(colours),
                              norm=BoundaryNorm(np.arange(0.5, len(colours) + 1), len(colours)), alpha=0.45,
                              aspect=aspect, interpolation="nearest")
                    legends.update({label: colour for label, colour in entries})
                    continue
                low, high = error_window if row["kind"] == "error" else window
                ax.imshow(np.ma.masked_invalid(np.asarray(planes[column], np.float32)), origin="lower",
                          cmap=magma if row["kind"] == "error" else gray, vmin=low, vmax=high, aspect=aspect,
                          interpolation="nearest")
        base = (0.12 + 0.16 * len(note_lines) + 0.34) / height
        for left, (low, high), cmap, label in (
                (0.03, window, gray, f"Ảnh: cửa sổ cố định [{window[0]:g}, {window[1]:g}]"),
                (0.33, error_window, magma, (f"Lỗi tuyệt đối: [{error_window[0]:g}, {error_window[1]:g}], sáng = lớn, "
                                            f"bão hòa trên {error_window[1]:g}"))):
            cax = fig.add_axes([left, base, 0.25, 0.11 / height])
            fig.colorbar(ScalarMappable(Normalize(low, high), cmap), cax=cax, orientation="horizontal")
            cax.tick_params(labelsize=7, colors=INK2, length=2)
            cax.set_title(label, fontsize=8, color=INK2, loc="left")
        handles = [Patch(color=BAD, label="NaN: ngoài lát sinh / crop / vùng hợp lệ")]
        handles += [Patch(color=colour, alpha=0.6, label=label) for label, colour in legends.items()]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.63, base - 0.06 / height), fontsize=8,
                   frameon=False, labelcolor=INK)
        if note_lines:
            fig.text(0.2 / width, 0.1 / height, "\n".join(note_lines), ha="left", va="bottom", fontsize=8,
                     color=INK2)
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=GALLERY_DPI, facecolor=SURFACE)
    finally:
        plt.close(fig)
    return {"path": str(path), "sha256": R._sha(path), "title": title, "kind": "gallery",
            "rows": [lines[0] for lines in captions], "columns": list(heads), "window": list(window),
            "error_window": list(error_window)}


def caption(unit):
    """Readable knobs of a planned unit or a unit record, ending with its track label."""
    parts = [INIT_TEXT.get(unit["init"], unit["init"]), ANCHOR_TEXT.get(unit["anchor"], unit["anchor"]),
             f"seed {unit['seed']}", f"t bắt đầu {unit['t_start']}, {unit['steps']} bước DDIM",
             f"CFG {float(unit['guidance']):g}", f"nhiễu ρ {float(unit['rho']):g}",
             CONDITION_TEXT.get(unit["condition"], unit["condition"])]
    if unit.get("field") == "F_small":
        parts.append("vùng sửa F_small")
    if unit.get("tv") == "ON":
        parts.append(f"z-TV bật ({unit.get('tv_support') or 'hỗ trợ theo config'})")
    if unit.get("intervention", "C0") != "C0":
        code = unit["intervention"]
        parts.append(f"can thiệp {code}: {INTERVENTION_TEXT.get(code, code)}")
    if unit.get("weights", "I12") != "I12":
        parts.append(f"trọng số {unit['weights']} (P4: 500 update từ I12)")
    if unit.get("replay"):
        parts.append("lần lặp lại cho floor số học")
    return " · ".join(parts) + " — " + L.track_label(unit)


def _reference_row(reference, key):
    if key in OVERLAYS:
        planes = None if reference.get(key) is None or reference.get("PRE") is None else (reference["PRE"],
                                                                                          reference[key])
        return _row(REFERENCE_TEXT[key], planes, "regions", overlay=key)
    reason = "không có (oracle: " + str(reference.get("oracle_status")) + ")" if key == "Q0" else "không có"
    return _row(REFERENCE_TEXT[key], reference.get(key), "image", reason)


def _unit_rows(state, unit, geometry, views, reference):
    planes, reason = _unit_planes(state, unit["key"], geometry)
    if unit.get("tv") == "ON":
        unit = dict(unit, tv_support=(state.units.get(unit["key"]) or {}).get("tv_support")
                    or state.cfg["p3"]["tv_support"])
    text = caption(unit)
    rows = [_row(f"{unit['unit']} · {VIEW_TEXT[view]} · {text}", planes and planes.get(view), "image", reason)
            for view in views]
    rows.append(_row(f"|{unit['unit']} RAW − V0| · lỗi tuyệt đối so VAE(POST)",
                     _difference(planes and planes.get("raw"), reference.get("V0")), "error",
                     reason or "thiếu V0"))
    return rows


def _gallery_note(alias, geometry, extra=""):
    lines = [(f"Ca {alias}: cột cố định = 3 mặt cắt qua tâm lõi PRE (ZYX {geometry['centres']}, RAS mm "
              f"{geometry['world']}) + axial ở mức lõi PRE z {geometry['levels_z']}; chọn từ PRE trước mọi output."),
             ("TRAIN_DIAGNOSTIC_ORACLE = có dùng thông tin hậu phẫu (POST ở khởi tạo/ngữ cảnh hoặc SDF TRAIN_OBSERVED): "
              "chẩn đoán TRAIN, không phải kết quả PRE-only. Hai ca TRAIN, một seed: mô tả, không kết luận lâm sàng.")]
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _figure_path(state, phase, name):
    return L._unique(state, state.output / "figures" / phase.lower() / name)


def _gallery(state, phase, alias, units, *, name, title, references, views=("raw",), extra=""):
    reference = state.ref_planes.get(alias)
    if not reference or not units:
        return None
    geometry = reference["geometry"]
    heads, kinds = _columns(geometry)
    rows = [_reference_row(reference, key) for key in references]
    for unit in units:
        rows += _unit_rows(state, unit, geometry, views, reference)
    window, error_window = _windows(state)
    return render_grid(_figure_path(state, phase, f"{alias}_{name}.png"), rows, heads=heads, kinds=kinds,
                       spacing=geometry["spacing"], title=title, note=_gallery_note(alias, geometry, extra),
                       window=window, error_window=error_window)


def _chunks(items, size):
    return [items[start:start + size] for start in range(0, len(items), size)] or [[]]


# ------------------------------------------------------------------------------------------------ charts ----

def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)


def _pilot_colours(state):
    return {alias: colour for alias, colour in zip(state.pilots, (BLUE, ORANGE))}


def _chart(state, fig, phase, name, title, note=""):
    """Title, note and an exclusive write of one chart PNG."""
    plt = _pyplot()
    path = _figure_path(state, phase, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, weight="bold")
        if note:
            fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=8, color=INK2)
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=CHART_DPI, facecolor=SURFACE)
    finally:
        plt.close(fig)
    return {"path": str(path), "sha256": R._sha(path), "title": title, "kind": "chart"}


def _median(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.median(values)) if values else None


def _floats(values):
    return np.asarray([np.nan if v is None else float(v) for v in values], float)


def p1_effects_chart(state, effects):
    """P1 effect dots: one panel per metric, y = the four effects, colour = pilot, marker = noise/t."""
    from matplotlib.lines import Line2D

    metrics = [m for m in P1_METRICS if any((r["space"], r["region"], r["metric"]) == m[:3] for r in effects)]
    if not metrics:
        return []
    plt = _pyplot()
    columns = 4
    lines = math.ceil((len(metrics) + 1) / columns)
    fig, axes = plt.subplots(lines, columns, figsize=(4.3 * columns, 3.2 * lines + 1.3), sharey=True,
                             squeeze=False, facecolor=SURFACE)
    colours = _pilot_colours(state)
    seeds = sorted({r["seed"] for r in effects})
    for index, metric in enumerate(metrics):
        ax = axes.flat[index]
        _style(ax)
        members = [r for r in effects if (r["space"], r["region"], r["metric"]) == metric[:3]]
        for y, (key, _) in enumerate(P1_EFFECTS):
            for r in members:
                value = r.get(key)
                if value is None or r["case"] not in colours:
                    continue
                side = -0.17 if state.pilots.index(r["case"]) == 0 else 0.17
                offset = side + (seeds.index(r["seed"]) - (len(seeds) - 1) / 2) * 0.06
                marker, hollow, _ = P1_MARKERS.get((r["noise"], int(r["timestep"])), ("D", False, ""))
                colour = colours[r["case"]]
                ax.scatter([value], [y + offset], s=44, marker=marker, facecolor=SURFACE if hollow else colour,
                           edgecolor=colour if hollow else SURFACE, linewidth=1.6 if hollow else 1.0, zorder=3)
        ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)
        ax.set_title(metric[3], fontsize=9, color=INK, loc="left")
    axes[0, 0].set_yticks(range(len(P1_EFFECTS)), [textwrap.fill(label, 22) for _, label in P1_EFFECTS])
    axes[0, 0].set_ylim(len(P1_EFFECTS) - 0.5, -0.5)
    for ax in axes.flat[len(metrics):]:
        ax.set_axis_off()
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor=colour,
                      markeredgecolor=SURFACE, label=f"ca {alias}") for alias, colour in colours.items()]
    handles += [Line2D([], [], linestyle="none", marker=marker, markersize=8, markeredgecolor=INK2,
                       markerfacecolor=SURFACE if hollow else INK2, label=text)
                for marker, hollow, text in P1_MARKERS.values()]
    legend_ax = axes.flat[len(metrics)]
    legend_ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    legend_ax.text(0.0, 0.18, textwrap.fill("Mỗi chấm: một (ca, timestep, seed nhiễu); seed xếp lệch dọc. Hiệu số của "
                                            "sai số: âm = nhánh đứng trước có sai số thấp hơn.", 40),
                   fontsize=8, color=INK2, transform=legend_ax.transAxes, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    note = ("TRAIN_DIAGNOSTIC_ORACLE: mọi ô P1 dùng SDF TRAIN_OBSERVED; chữ O = POST ở khởi tạo hoặc ngữ cảnh. "
            "Không có floor cho một bước: mô tả, không kiểm định. Trục x riêng từng ô; bảng đầy đủ: p1/effects.csv.")
    return [_chart(state, fig, "P1", "p1_effects.png", "P1 — hiệu ứng một bước của initializer và ngữ cảnh ngoài "
                   "vùng sửa", note)]


def comparison_chart(state, table, ids, phase, name, title):
    """Per-pilot paired effects at seed 11: ΔMAE and ΔSSIM3D of the primary ROI with the numeric floor band."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    specs = [table[cid] for cid in ids if cid in table]
    if not specs:
        return []
    plt = _pyplot()
    colours = _pilot_colours(state)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 1.9 + 0.62 * len(specs)), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    panels = (("delta_mae", "floor_mae", "ΔMAE vùng chính (ứng viên − tham chiếu); âm = tốt hơn"),
              ("delta_ssim3d", "floor_ssim3d", "ΔSSIM3D vùng chính; dương = tốt hơn"))
    for ax, (metric, floor_key, heading) in zip(axes[0], panels):
        _style(ax)
        for y, comparison in enumerate(specs):
            for index, alias in enumerate(state.pilots):
                row = comparison["pilots"].get(alias) or {}
                level = y + (-0.17 if index == 0 else 0.17)
                floor, value = row.get(floor_key), row.get(metric)
                if floor is not None:
                    ax.barh(level, 2 * floor, left=-floor, height=0.24, color=FLOOR_FILL, zorder=1)
                if value is not None:
                    ax.scatter([value], [level], s=48, facecolor=colours[alias], edgecolor=SURFACE, linewidth=1.0,
                               zorder=3)
                elif metric == "delta_mae":
                    ax.annotate(f"{alias}: {row.get('label') or 'NA'}", xy=(0.01, level),
                                xycoords=("axes fraction", "data"), fontsize=7, color=INK2, va="center")
        ax.axvline(0, color=AXIS, linewidth=1.0, zorder=2)
        ax.set_title(heading, fontsize=9, color=INK, loc="left")
    labels = [f"{c['id']}\n({KIND_TEXT.get(c['kind'], c['kind'])})" for c in specs]
    axes[0, 0].set_yticks(range(len(specs)), labels, fontsize=8)
    axes[0, 0].set_ylim(len(specs) - 0.5, -0.5)
    for y, comparison in enumerate(specs):
        axes[0, 1].annotate(textwrap.fill(str(comparison["pilot_label"]), 34), xy=(1.02, y),
                            xycoords=("axes fraction", "data"), fontsize=7.5, color=INK2, va="center",
                            annotation_clip=False)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor=colour,
                      markeredgecolor=SURFACE, label=f"ca {alias}") for alias, colour in colours.items()]
    handles.append(Patch(color=FLOOR_FILL, label="± floor số học (5 × |replay1 − replay2|)"))
    fig.legend(handles=handles, loc="lower right", ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 0.8, 0.93))
    note = ("Seed 11, sàng lọc (SCREEN_ONLY). Nhãn bên phải: nhãn hai pilot của so sánh. Vùng chính = C (C_small cho "
            "F_small). Nhánh T/U dùng floor replay I12 làm proxy. Bảng: comparisons_seed11.csv.")
    return [_chart(state, fig, phase, name, title, note)]


def trajectory_chart(state):
    """P2 per-step latent x0-MSE vs zP on C and G_O: hue = track (FILL/ORACLE), dash = anchor."""
    from matplotlib.lines import Line2D

    get, arms, seed = L.lookup(state), state.cfg["p2"]["arms"], state.cfg["seeds"]["screen"]
    plt = _pyplot()
    fig, axes = plt.subplots(2, len(state.pilots), figsize=(7.4 * len(state.pilots), 8.6), squeeze=False,
                             facecolor=SURFACE)
    drawn = 0
    for column, alias in enumerate(state.pilots):
        for line, roi in enumerate(("C", "G_O")):
            ax = axes[line, column]
            _style(ax)
            for arm, (init, anchor) in arms.items():
                record = get(alias, arm, seed)
                curve = (record or {}).get("curve") or []
                if not record or record.get("status") != "COMPLETE" or not curve:
                    continue
                ax.plot([c["step"] for c in curve], _floats(c.get(f"x0_mse_{roi}") for c in curve),
                        color=BLUE if init == "FILL" else ORANGE, linestyle=ANCHOR_DASH[anchor], linewidth=2,
                        solid_capstyle="round", dash_capstyle="round")
                drawn += 1
            ax.set_ylim(bottom=0)
            ax.set_title(f"{alias} · x0-MSE latent so zP trên {roi}", fontsize=9, color=INK, loc="left")
            ax.set_xlabel("bước đã chạy (bước 0 = t 501)", fontsize=8, color=INK2)
    if not drawn:
        plt.close(fig)
        return []
    handles = [Line2D([], [], color=BLUE if init == "FILL" else ORANGE, linestyle=ANCHOR_DASH[anchor], linewidth=2,
                      label=f"{arm}: {INIT_TEXT[init]}, {ANCHOR_TEXT[anchor]}") for arm, (init, anchor) in arms.items()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    note = "Màu = track khởi tạo, nét = neo. Mọi nhánh dùng SDF TRAIN_OBSERVED: TRAIN_DIAGNOSTIC_ORACLE, seed 11."
    return [_chart(state, fig, "P2", "p2_trajectories.png", "P2 — sai số x0 dự đoán theo từng bước sampler", note)]


def p4a_chart(state, record):
    """P4-A: area share vs share of the whole-crop epsilon loss of core / G / rest, per pilot and t."""
    from matplotlib.patches import Patch

    rows = record.get("contributions") or []
    if not rows:
        return []
    plt = _pyplot()
    timesteps = sorted({int(r["timestep"]) for r in rows})
    bars = (("area", "I12", "diện tích (trọng số latent)"), ("loss", "I12", "loss ε · I12 bước 500"),
            ("loss", "K1_converted", "loss ε · K1 sau chuyển đổi"))
    fig, axes = plt.subplots(1, len(state.pilots), figsize=(7.6 * len(state.pilots), 1.6 + 0.4 * len(timesteps) * 3),
                             squeeze=False, sharex=True, facecolor=SURFACE)
    for ax, alias in zip(axes[0], state.pilots):
        _style(ax)
        ax.grid(False, axis="y")
        labels, y = [], 0
        for t in timesteps:
            for what, stage, text in bars:
                members = [r for r in rows if r["case"] == alias and int(r["timestep"]) == t and r["stage"] == stage]
                labels.append(f"t={t} · {text}")
                if not members:
                    ax.annotate("NA", xy=(0.01, y), xycoords=("axes fraction", "data"), fontsize=8, color=INK2,
                                va="center")
                    y += 1
                    continue
                shares = {}
                for name, _, _ in PARTITION_COLOURS:
                    if what == "area":
                        shares[name] = _median(r.get(f"eps_{name}_fraction") for r in members)
                    else:
                        shares[name] = _median((r.get(f"eps_{name}_contribution") or 0) / r["eps_whole_from_partition"]
                                               for r in members if r.get("eps_whole_from_partition"))
                left = 0.0
                for name, _, colour in PARTITION_COLOURS:
                    width = shares.get(name) or 0.0
                    ax.barh(y, width, left=left, height=0.66, color=colour, edgecolor=SURFACE, linewidth=2)
                    left += width
                ax.annotate(f"lõi {100 * (shares.get('core') or 0):.1f}%", xy=(min(left, 1.0) + 0.01, y),
                            fontsize=8, color=INK2, va="center")
                y += 1
            y += 0.4
        positions = [i + 0.4 * (i // 3) for i in range(len(labels))]
        ax.set_yticks(positions, labels, fontsize=8)
        ax.set_ylim(max(positions) + 0.6, -0.6)
        ax.set_xlim(0, 1.17)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(f"{alias}", fontsize=10, color=INK, loc="left")
    handles = [Patch(color=colour, label=text) for _, text, colour in PARTITION_COLOURS]
    fig.legend(handles=handles, loc="lower right", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    note = ("Tuple cố định = lát P1 của hai pilot, đích V1 (posterior sample POST), SDF TRAIN_OBSERVED; trung vị "
            "3 seed đánh giá. Phân vùng không chồng: lõi / G / phần còn lại.")
    return [_chart(state, fig, "P4", "p4a_loss_share.png", "P4-A — phần diện tích và phần loss ε toàn crop theo "
                   "vùng", note)]


def p4b_chart(state, record):
    """P4-B: fixed-tuple fit (fixed noise, t 501) and fresh-noise readouts over the 200 updates."""
    from matplotlib.lines import Line2D

    checkpoints = {int(step): value for step, value in (record.get("checkpoints") or {}).items()}
    if not checkpoints:
        return []
    plt = _pyplot()
    steps = sorted(checkpoints)
    fit = _floats(checkpoints[s].get("fit_x0_mse_whole_mean") for s in steps)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), squeeze=False, facecolor=SURFACE)
    ax = axes[0, 0]
    _style(ax)
    ax.plot(steps, fit, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
            markeredgewidth=1.2, solid_capstyle="round")
    reduction = float(state.cfg["p4"]["b"]["fit_reduction"])
    if np.isfinite(fit[0]):
        ax.axhline(fit[0] * (1 - reduction), color=INK2, linewidth=1, linestyle="--")
        ax.annotate(f"ngưỡng FIT_SIGNAL: giảm ≥ {reduction:.0%} so bước 0", xy=(steps[0], fit[0] * (1 - reduction)),
                    xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
    if np.isfinite(fit[-1]):
        ax.annotate(f"{fit[-1]:.3g}", xy=(steps[-1], fit[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Tuple cố định (nhiễu cố định, t {state.cfg['p4']['b']['timestep']}) · nhãn {record.get('label')}",
                 fontsize=9, color=INK, loc="left")
    ax.set_xlabel("số update", fontsize=8, color=INK2)
    ax = axes[0, 1]
    _style(ax)
    curves = [r for r in record.get("curves") or [] if r.get("stage") == "B_fresh"]
    timesteps = sorted({int(r["timestep"]) for r in curves})
    markers, dashes = ("o", "s", "^", "D"), ("-", "--", ":", "-.")
    for index, t in enumerate(timesteps):
        values = _floats(_median(r["x0_mse_whole"] for r in curves if int(r["timestep"]) == t and int(r["step"]) == s)
                         for s in steps)
        ax.plot(steps, values, color=ORANGE, linestyle=dashes[index % 4], marker=markers[index % 4], markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.2, linewidth=2, solid_capstyle="round")
        if np.isfinite(values[-1]):
            ax.annotate(f"t={t}", xy=(steps[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=INK2, va="center")
    ax.set_ylim(bottom=0)
    ax.set_title("Nhiễu mới (3 seed đánh giá), trung vị theo lát", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("số update", fontsize=8, color=INK2)
    handles = [Line2D([], [], color=BLUE, marker="o", linewidth=2, label="tuple cố định: x0-MSE trung bình 8 lát")]
    handles += [Line2D([], [], color=ORANGE, linestyle=dashes[i % 4], marker=markers[i % 4], linewidth=2,
                       label=f"nhiễu mới t={t}") for i, t in enumerate(timesteps)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    note = ("8 lát lõi TRAIN cố định (4 mỗi pilot), đích V1, prompt đúng, text dropout tắt: đo khả năng fit, không "
            "phải tổng quát hóa. Bảng: p4/P4-B/curves.csv.")
    return [_chart(state, fig, "P4", "p4b_fit.png", "P4-B — fit một tuple cố định từ I12 (≤ 200 update)", note)]


def learning_charts(state):
    """P4-C/D fixed-tuple readouts at 0/250/500 updates per pilot and t; one figure per ROI."""
    from matplotlib.lines import Line2D

    arms = [arm for arm in PL.TRAIN_ARMS if (state.arms.get(arm) or {}).get("status") == "COMPLETE"]
    if not arms:
        return []
    plt = _pyplot()
    start_rows = (state.arms.get("P4-A") or {}).get("rows") or []
    stops = sorted(int(v) for v in state.cfg["p4"]["train"]["checkpoints"])
    timesteps = [int(t) for t in state.cfg["p4"]["a"]["timesteps"]]
    group_c = set(state.cfg["p4"]["arms_c"])
    figures = []
    for roi in ("C", "G_O"):
        fig, axes = plt.subplots(len(state.pilots), len(timesteps), figsize=(5.0 * len(timesteps),
                                                                              3.5 * len(state.pilots) + 1.6),
                                 squeeze=False, facecolor=SURFACE)
        for i, alias in enumerate(state.pilots):
            for j, t in enumerate(timesteps):
                ax = axes[i, j]
                _style(ax)
                pick = lambda rows, stage, roi=roi, alias=alias, t=t: _median(
                    r.get(f"x0_mse_{roi}") for r in rows
                    if r["stage"] == stage and r["case"] == alias and int(r["timestep"]) == t)
                start = pick(start_rows, "I12")
                for arm in arms:
                    rows = state.arms[arm].get("eval_rows") or []
                    values = [start if stop == 0 else pick(rows, f"{arm}_{stop}") for stop in stops]
                    dash, marker = ARM_STYLE[arm]
                    ax.plot(stops, _floats(values), color=BLUE if arm in group_c else ORANGE, linestyle=dash,
                            marker=marker, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2, linewidth=2,
                            solid_capstyle="round", dash_capstyle="round")
                ax.set_xticks(stops)
                ax.set_title(f"{alias} · t={t}", fontsize=9, color=INK, loc="left")
                if i == len(state.pilots) - 1:
                    ax.set_xlabel("số update (0 = I12 bước 500)", fontsize=8, color=INK2)
        handles = [Line2D([], [], color=BLUE if arm in group_c else ORANGE, linestyle=ARM_STYLE[arm][0],
                          marker=ARM_STYLE[arm][1], linewidth=2, label=ARM_TEXT[arm]) for arm in arms]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
        fig.tight_layout(rect=(0, 0.12, 1, 0.94))
        note = (f"x0-MSE latent trên {roi} của tuple cố định (lát P1 hai pilot, đích V1), trung vị theo lát × 3 seed "
                "đánh giá. Màu = nhóm (xanh P4-C, cam P4-D), nét/điểm = nhánh. Trục y riêng từng ô; pilot nằm trong "
                "18 ca update: đọc TRAIN.")
        figures += [_chart(state, fig, "P4", f"p4_learning_{roi}.png",
                           f"P4-C/D — sai số tuple cố định theo số update · {roi}", note)]
    return figures


def seed_chart(state, record):
    """P5 seed check of the frozen pair: relative MAE and ΔSSIM3D per pilot and seed, with the thresholds."""
    from matplotlib.lines import Line2D

    per_seed = (record or {}).get("per_seed") or {}
    if not per_seed:
        return []
    plt = _pyplot()
    effects = state.cfg["effects"]
    colours = _pilot_colours(state)
    markers = {int(seed): marker for seed, marker in zip(state.cfg["seeds"]["all"], ("o", "s", "^"))}
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.4 + 0.7 * len(per_seed)), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    aliases = [alias for alias in state.pilots if alias in per_seed]
    for ax, (key, threshold, heading) in zip(axes[0], (
            ("relative_mae", -float(effects["mae_relative_reduction"]), "MAE tương đối (âm = tốt hơn)"),
            ("delta_ssim3d", float(effects["ssim3d_gain"]), "ΔSSIM3D (dương = tốt hơn)"))):
        _style(ax)
        for y, alias in enumerate(aliases):
            for seed, row in per_seed[alias].items():
                value = (row or {}).get(key)
                if value is None:
                    continue
                ax.scatter([value], [y], s=52, marker=markers.get(int(seed), "D"), facecolor=colours.get(alias, INK2),
                           edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.axvline(0, color=AXIS, linewidth=1.0)
        ax.axvline(threshold, color=INK2, linewidth=1.0, linestyle="--")
        ax.set_title(heading + f" · ngưỡng {threshold:+g}", fontsize=9, color=INK, loc="left")
    axes[0, 0].set_yticks(range(len(aliases)), aliases)
    axes[0, 0].set_ylim(len(aliases) - 0.5, -0.5)
    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=8, markerfacecolor=INK2,
                      markeredgecolor=SURFACE, label=f"seed {seed}") for seed, marker in markers.items()]
    fig.legend(handles=handles, loc="lower right", ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 0.9))
    note = (f"Cặp đã khóa {record.get('pair')}; nhãn {record.get('label')}. Ba seed sampling của cùng trọng số: không "
            "phải ba lần train hay ba bệnh nhân.")
    return [_chart(state, fig, "P5", "p5_seed_check.png", "P5 — kiểm seed 11/22/33 của cặp đã khóa", note)]


def replication_chart(state, name, result):
    """P5 replication: per-patient relative MAE and ΔSSIM3D (seeds averaged first) with the summary CI."""
    table = [row for row in (result or {}).get("table") or []]
    if not table:
        return []
    plt = _pyplot()
    effects, summary = state.cfg["effects"], result.get("summary") or {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.4 + 0.5 * len(table)), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    for ax, (key, threshold, ci_key, heading) in zip(axes[0], (
            ("relative_mae", -float(effects["mae_relative_reduction"]), "bootstrap_ci95_mean_relative_mae",
             "MAE tương đối theo bệnh nhân (âm = tốt hơn)"),
            ("delta_ssim3d", float(effects["ssim3d_gain"]), "bootstrap_ci95_mean_delta_ssim3d",
             "ΔSSIM3D theo bệnh nhân (dương = tốt hơn)"))):
        _style(ax)
        ci = summary.get(ci_key)
        if ci:
            ax.axvspan(ci[0], ci[1], color=FLOOR_FILL, zorder=0)
        for y, row in enumerate(table):
            if row.get(key) is not None:
                ax.scatter([row[key]], [y], s=52, facecolor=BLUE, edgecolor=SURFACE, linewidth=1.0, zorder=3)
            else:
                ax.annotate("NA", xy=(0.01, y), xycoords=("axes fraction", "data"), fontsize=8, color=INK2,
                            va="center")
        ax.axvline(0, color=AXIS, linewidth=1.0)
        ax.axvline(threshold, color=INK2, linewidth=1.0, linestyle="--")
        ax.set_title(heading, fontsize=9, color=INK, loc="left")
    axes[0, 0].set_yticks(range(len(table)), [row["case"] for row in table])
    axes[0, 0].set_ylim(len(table) - 0.5, -0.5)
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    note = (f"Track {name} ({result.get('condition')}); nhãn {summary.get('label')}; xám = CI95 bootstrap của trung bình "
            "(mô tả, n ≤ 6); nét đứt = ngưỡng thực hành đã khóa.")
    return [_chart(state, fig, "P5", f"p5_replication_{name}.png", f"P5 — replication trên các ca xác nhận · {name}",
                   note)]


# ----------------------------------------------------------------------------------------- phase figures ----

def p0_figures(state):
    """P0 reference gallery per pilot: inputs, ROI overlays, the fill no-op and the POST/VAE references."""
    figures = []
    for alias in state.pilots:
        reference = state.ref_planes.get(alias)
        if not reference:
            continue
        geometry = reference["geometry"]
        heads, kinds = _columns(geometry)
        rows = [_reference_row(reference, key) for key in
                ("PRE", "regions", "f_small", "F0", "FV0", "P0", "V0", "V1", "Q0")]
        window, error_window = _windows(state)
        figures.append(render_grid(_figure_path(state, "P0", f"{alias}_references.png"), rows, heads=heads,
                                   kinds=kinds, spacing=geometry["spacing"], window=window,
                                   error_window=error_window, title=f"P0 · {alias} · đầu vào, vùng đo và mốc tham "
                                                                    "chiếu (chưa có output UNet)",
                                   note=_gallery_note(alias, geometry, "POST thật, V0, V1, Q0 chứa thông tin hậu "
                                                                       "phẫu: mốc tham chiếu/oracle, không deployable.")))
    return figures


def p1_figures(state, effects):
    """P1: effect dots and, per pilot, the decoded one-step x0 of the four cells (t 501, seed 11, AR)."""
    figures = p1_effects_chart(state, effects)
    p1 = state.cfg["p1"]
    window, error_window = _windows(state)
    for alias in state.pilots:
        case = state.cases.get(alias)
        images = {cell: state.cache.get("p1_images", {}).get((alias, cell)) for cell in p1["cells"]}
        if case is None or all(image is None for image in images.values()):
            continue
        slices = [int(z) for z in case.r2.p1_slices]
        pick = sorted({int(v) for v in np.rint(np.linspace(0, len(slices) - 1, min(6, len(slices))))})
        planes = lambda stack, pick=pick: (None if stack is None else
                                           [np.asarray(stack[i][:, ::-1], np.float32) for i in pick])
        frames = case.r2.frames
        v0 = planes(frames["V0"][slices])
        rows = [_row("PRE thật (đầu vào)", planes(case.arrays["pre_image"][slices])),
                _row(REFERENCE_TEXT["P0"], planes(frames["P0"][slices])), _row(REFERENCE_TEXT["V0"], v0)]
        for cell in p1["cells"]:
            inside, outside = cell.split("-")
            track = "+".join(["TRAIN_OBSERVED_SDF"] + (["ORACLE_INIT"] if inside == "O" else [])
                             + (["POST_CONTEXT"] if outside == "O" else []))
            text = (f"{cell} · {CELL_TEXT[cell]} · x0 một bước tại t={p1['sample_timestep']}, seed "
                    f"{state.cfg['seeds']['screen']}, nhiễu AR ρ {p1['rho']:g}, CFG {p1['guidance']:g} — "
                    f"TRAIN_DIAGNOSTIC_ORACLE:{track}")
            x0 = planes(images[cell])
            rows += [_row(text, x0, "image", "điều kiện lỗi hoặc NA (xem p1/conditions.csv)"),
                     _row(f"|{cell} x0 − V0| · lỗi tuyệt đối", _difference(x0, v0), "error", "NA")]
        figures.append(render_grid(
            _figure_path(state, "P1", f"{alias}_one_step.png"), rows, heads=[f"Axial z={slices[i]} · lát P1"
                                                                            for i in pick],
            kinds=[0] * len(pick), spacing=[float(v) for v in case.family.spacing], window=window,
            error_window=error_window,
            title=f"P1 · {alias} · x0 một bước của bốn ô initializer × ngữ cảnh (trên lát P1 cố định)",
            note=(f"Lát P1 = {len(slices)} lát cố định trước output; hiển thị {len(pick)} lát cách đều. Cả bốn ô dùng SDF "
                  "TRAIN_OBSERVED (thông tin hậu phẫu): chẩn đoán TRAIN, không phải PRE-only.")))
    return figures


def _units(state, phase):
    cfg, selection = state.cfg, state.locks.get("p1_selection")
    if phase == "P2":
        return PL.p2_units(cfg, state.pilots)
    if phase == "P3":
        distinct = {alias: state.cases[alias].r2.field_small.get("distinct") == "DISTINCT"
                    for alias in state.pilots if alias in state.cases}
        return PL.p3_units(cfg, state.pilots, selection, field_distinct=distinct)
    if phase == "P4":
        return [unit for arm in PL.TRAIN_ARMS for unit in PL.p4_endpoint_units(cfg, state.pilots, arm)
                if (state.arms.get(arm) or {}).get("status") == "COMPLETE"]
    return []


def _baselines(state, alias, track):
    """The seed-11 P2 baseline unit (B-FP or B-OP) of a pilot as a planned unit."""
    name = "B-FP" if track == "FILL" else "B-OP"
    return next((u for u in PL.p2_units(state.cfg, state.pilots) if u["case"] == alias and u["name"] == name
                 and not u["replay"]), None)


def p2_figures(state):
    """P2: paired-effect chart, per-step curves, FILL/ORACLE galleries and the snapshot progression."""
    table = L.comparisons(state)
    figures = comparison_chart(state, table, [cid for cid in table if cid.startswith("B-")], "P2",
                               "p2_comparisons.png", "P2 — ngữ cảnh ngoài vùng sửa và initializer (seed 11)")
    figures += trajectory_chart(state)
    arms = state.cfg["p2"]["arms"]
    units = [u for u in _units(state, "P2") if not u["replay"]]
    for alias in state.pilots:
        for track, references in (("FILL", ("PRE", "P0", "FV0", "V0")), ("ORACLE", ("PRE", "P0", "Q0", "V0"))):
            chosen = [u for u in units if u["case"] == alias and arms[u["name"]][0] == track]
            figure = _gallery(state, "P2", alias, chosen, name=f"p2_{track.lower()}", references=references,
                              views=("raw", "composed"),
                              title=f"P2 · {alias} · track {track}: neo PRE / POST ngoài vùng sửa / thả neo")
            if figure:
                figures.append(figure)
        figure = _snapshots(state, alias, [u for u in units if u["case"] == alias and u["name"] in
                                          state.cfg["p2"]["sealed_arms"]])
        if figure:
            figures.append(figure)
    return figures


def _snapshots(state, alias, units):
    reference = state.ref_planes.get(alias)
    if not reference or not units:
        return None
    geometry = reference["geometry"]
    heads, kinds = _columns(geometry)
    rows = [_reference_row(reference, "V0")]
    for unit in units:
        planes, reason = _unit_planes(state, unit["key"], geometry)
        for step, snap in sorted(((planes or {}).get("snapshots") or {}).items()):
            rows.append(_row(f"{unit['unit']} · x0 dự đoán (pred_original) sau bước {step} (t={snap['timestep']}) · "
                             + caption(unit), snap["planes"]))
        rows.append(_row(f"{unit['unit']} · RAW cuối · {caption(unit)}", planes and planes.get("raw"), "image",
                         reason or "không có"))
    window, error_window = _windows(state)
    return render_grid(_figure_path(state, "P2", f"{alias}_p2_snapshots.png"), rows, heads=heads, kinds=kinds,
                       spacing=geometry["spacing"], window=window, error_window=error_window,
                       title=f"P2 · {alias} · tiến trình x0 dự đoán của hai baseline (không chọn bước đẹp)",
                       note=_gallery_note(alias, geometry, "Snapshot = pred_original_sample của đúng scheduler.step, "
                                                           "trước neo; bước cố định đầu/giữa/cuối."))


def p3_figures(state):
    """P3: paired-effect chart and per-pilot galleries (chunks of five units) with the P2 baseline first."""
    table = L.comparisons(state)
    figures = comparison_chart(state, table, [cid for cid in table if cid.startswith("P3")], "P3",
                               "p3_comparisons.png", "P3 — các nút phụ so baseline cùng track (seed 11)")
    units = _units(state, "P3")
    for alias in state.pilots:
        for track in ("FILL", "ORACLE"):
            chosen = [u for u in units if u["case"] == alias and PL.track(u) == track]
            baseline = _baselines(state, alias, track)
            for number, chunk in enumerate(_chunks(chosen, MAX_UNITS_PER_GALLERY), start=1):
                if not chunk:
                    continue
                references = ("P0", "V0") + (("f_small",) if any(u["field"] == "F_small" for u in chunk) else ())
                figure = _gallery(state, "P3", alias, ([baseline] if baseline else []) + chunk,
                                  name=f"p3_{track.lower()}_{number}", references=references,
                                  title=f"P3 · {alias} · track {track} · phần {number}")
                if figure:
                    figures.append(figure)
    return figures


def p4_figures(state):
    """P4: loss-share audit, fixed-tuple fit, learning curves, arm comparisons and endpoint galleries."""
    figures = []
    if (state.arms.get("P4-A") or {}).get("status") == "COMPLETE":
        figures += p4a_chart(state, state.arms["P4-A"])
    if (state.arms.get("P4-B") or {}).get("status") == "COMPLETE":
        figures += p4b_chart(state, state.arms["P4-B"])
    figures += learning_charts(state)
    table = L.comparisons(state)
    figures += comparison_chart(state, table, [cid for cid in table if cid.startswith(("T", "U"))], "P4",
                                "p4_comparisons.png", "P4 — endpoint các nhánh học so nhánh đối chứng (seed 11)")
    units = _units(state, "P4")
    for alias in state.pilots:
        for track in ("FILL", "ORACLE"):
            chosen = [u for u in units if u["case"] == alias and PL.track(u) == track]
            baseline = _baselines(state, alias, track)
            for number, chunk in enumerate(_chunks(chosen, MAX_UNITS_PER_GALLERY), start=1):
                if not chunk:
                    continue
                figure = _gallery(state, "P4", alias, ([baseline] if baseline else []) + chunk,
                                  name=f"p4_{track.lower()}_{number}", references=("P0", "V0"),
                                  title=f"P4 · {alias} · endpoint track {track} · phần {number}",
                                  extra="Trọng số P4 = TRAIN diagnostic restart, không phải model sản xuất.")
                if figure:
                    figures.append(figure)
    return figures


def p5_figures(state):
    """P5: seed check, replication charts and one gallery per confirmation case (seed 11)."""
    record = getattr(state, "p5", None) or {}
    figures = seed_chart(state, record.get("seed_check"))
    for name, result in (record.get("replication") or {}).items():
        figures += replication_chart(state, name, result)
    freeze = state.locks.get("freeze") or {}
    if not freeze.get("pair") or not record.get("replication"):
        return figures
    units = PL.replication_units(state.cfg, state.cohort["confirmation"], freeze, state.locks.get("p1_selection"))
    screen = state.cfg["seeds"]["screen"]
    for alias in state.cohort["confirmation"]:
        chosen = [u for u in units if u["case"] == alias and u["seed"] == screen]
        figure = _gallery(state, "P5", alias, chosen, name="p5_confirmation", references=("PRE", "P0", "V0"),
                          title=f"P5 · {alias} · ca xác nhận: cặp đã khóa ở seed {screen}",
                          extra="Ca xác nhận không vào lượt update r2; K1/I12 đã thấy ca này trước r2.")
        if figure:
            figures.append(figure)
    return figures


# ------------------------------------------------------------------------------------------------ tables ----

def unit_table(state, phase=None):
    out = []
    for record in state.units.values():
        if phase and record.get("phase") != phase:
            continue
        get = lambda region, metric, record=record: DE.value(record, region, metric)
        out.append({"key": record.get("key"), "phase": record.get("phase"), "case": record.get("case"),
                    "arm": record.get("template"), "seed": record.get("seed"), "condition": record.get("condition"),
                    "status": record.get("status"), "track": record.get("track"), "batch": record.get("batch"),
                    "seconds": record.get("seconds"), "peak_gib": record.get("peak_gib"),
                    "preserve_max": record.get("preserve_max"),
                    "preserve_within_tolerance": record.get("preserve_within_tolerance"),
                    "C_mae_raw_vs_V0": get("C", "mae"), "C_ssim3d_raw_vs_V0": get("C", "ssim3d"),
                    "G_O_mae_raw_vs_V0": get("G_O", "mae"),
                    "reason": record.get("na_reason") or record.get("error") or ""})
    return out


def comparison_table(state, prefixes=None):
    rows = L._comparison_rows(L.comparisons(state))
    keep = ("comparison", "kind", "track", "pilot_label", "case", "label", "direction", "primary_region",
            "candidate_mae", "reference_mae", "delta_mae", "floor_mae", "relative_mae", "delta_ssim3d",
            "floor_ssim3d", "guard_G_mae", "guard_C_gradient", "guard_outside_F", "batch_mismatch",
            "device_mismatch", "candidate_status", "reference_status")
    return [{key: row.get(key) for key in keep} for row in rows
            if not prefixes or str(row["comparison"]).startswith(tuple(prefixes))]


def floor_table(state, *, short=True):
    rows = DE.floor_rows(L.floors(state))
    if short:
        rows = [row for row in rows if row["view"] == "raw" and row["reference"] == "V0"
                and row["region"] in ("C", "G_O", "C_small", "G_small") and row["metric"] in ("mae", "ssim3d")]
    return rows


def p0_tables(state):
    status = state.status.get("P0") or {}
    global_rows = [{"check": key, "value": value} for key, value in (status.get("global") or {}).items()]
    cases = [{"case": alias, "pass": value} for alias, value in (status.get("cases") or {}).items()]
    regions = []
    for alias in state.pilots:
        case = state.cases.get(alias)
        if case is None or getattr(case, "r2", None) is None:
            continue
        r2 = case.r2
        record = r2.region_record
        regions.append({"case": alias, **{f"{name}_ml": (record.get(name) or {}).get("ml")
                                          for name in ("C", "G_O", "F_O", "G", "outside_F")},
                        **{f"{name}_excluded_fraction": (record.get(name) or {}).get("excluded_fraction")
                           for name in ("C", "G_O", "F_O")},
                        "E_cells": int(r2.E.sum()), "V_cells": int(r2.V.sum()), "O_cells": int(r2.O.sum()),
                        "F_small_distinct": r2.field_small.get("distinct"),
                        "F_small_comparison": r2.field_small.get("comparison_status"),
                        "condition_support": r2.condition_support.get("status"),
                        "p1_slices": len(r2.p1_slices), "axial_levels_z": case.levels_z,
                        "oracle": (getattr(case, "oracle_record", None) or {}).get("status"),
                        "train_observed": getattr(case, "train_status", None)})
    cohort = getattr(state, "cohort", None) or {}
    cohort_rows = [{"role": "confirmation", "case": alias, "flag": cohort.get("flags", {}).get(alias)}
                   for alias in cohort.get("confirmation", [])]
    cohort_rows += [{"role": "adaptation", "case": alias, "flag": cohort.get("flags", {}).get(alias)}
                    for alias in cohort.get("adaptation", [])]
    return global_rows, cases, regions, cohort_rows


def p1_tables(state):
    records = list(state.p1.values())
    if not records:
        return [], [], [], []
    conditions = [{key: record.get(key) for key in ("case", "id", "family", "cell", "timestep", "seed", "noise",
                                                     "intervention", "status", "forward_run", "reused_from",
                                                     "na_reason", "error")} for record in records]
    effects = PL.p1_effects(records, state.cfg)
    selection = state.locks.get("p1_selection") or {}
    chosen = {item["code"]: item["role"] for item in selection.get("selected", [])}
    picks = [{"code": code, "median_relative_change_C": value, "pairs": (selection.get("pairs") or {}).get(code),
              "kind": (selection.get("kinds") or {}).get(code), "selected": chosen.get(code, "")}
             for code, value in (selection.get("medians") or {}).items()]
    return conditions, effects, picks, PL.p1_sample_vs_mean(records, state.cfg)


def p4_tables(state):
    arms = [{"arm": name, "status": record.get("status"), "label": record.get("label"),
             "updates_done": record.get("updates_done"), "objective": record.get("objective"),
             "seconds": record.get("seconds"), "peak_gib": record.get("peak_gib"),
             "microbatch": record.get("microbatch_end") or record.get("microbatch"),
             "precision": record.get("precision"), "draws_match_expected": record.get("draws_match_expected"),
             "reload_pass": (record.get("reload") or {}).get("pass"),
             "weights_bytes": (record.get("weights") or {}).get("bytes"),
             "weights_on_drive": (record.get("weights") or {}).get("uploaded_to_drive"),
             "reason": record.get("reason") or record.get("error") or ""}
            for name, record in sorted(state.arms.items())]
    a = state.arms.get("P4-A") or {}
    keep = ("stage", "case", "timestep", "rows", "x0_mse_C_median", "x0_mse_G_O_median", "x0_mse_outside_F_median",
            "x0_mse_whole_median", "eps_mse_C_median", "eps_mse_whole_median")
    summary = [{key: row.get(key) for key in keep} for row in a.get("summary") or []]
    b = state.arms.get("P4-B") or {}
    checkpoints = [{"step": int(step), **value} for step, value in sorted((b.get("checkpoints") or {}).items(),
                                                                         key=lambda item: int(item[0]))]
    return arms, summary, checkpoints


def p5_tables(state, record=None):
    record = record or getattr(state, "p5", None) or {}
    freeze = state.locks.get("freeze") or {}
    freeze_rows = [dict(item, qualified=item["id"] in (freeze.get("qualified") or []),
                        chosen=item["id"] == freeze.get("candidate")) for item in freeze.get("considered") or []]
    seed_rows = []
    for name in ("seed_check", "seed_check_fill_track"):
        for alias, seeds in ((record.get(name) or {}).get("per_seed") or {}).items():
            for seed, row in seeds.items():
                seed_rows.append({"check": name, "case": alias, "seed": seed, "label": row.get("label"),
                                  "relative_mae": row.get("relative_mae"), "delta_ssim3d": row.get("delta_ssim3d"),
                                  "mae_beyond_floor": row.get("mae_beyond_floor"),
                                  "ssim3d_beyond_floor": row.get("ssim3d_beyond_floor")})
    bridge = [dict(row, case=alias) for alias, row in ((record.get("bridge") or {}).get("pilots") or {}).items()]
    replication = {name: result.get("table") or [] for name, result in (record.get("replication") or {}).items()}
    summary = [dict(result.get("summary") or {}, track=name) for name, result in (record.get("replication") or {}).items()]
    return freeze_rows, seed_rows, bridge, replication, summary


def phase_rows(state):
    out = []
    for phase in L.PHASES:
        value = state.status.get(phase) or {}
        if not value:
            out.append({"phase": phase, "status": "NOT_RUN"})
            continue
        out.append({"phase": phase, "status": value.get("status") or ("PASS" if value.get("pass") else
                                                                      "FAIL" if value.get("pass") is False else None),
                    "detail": {key: item for key, item in value.items() if key not in ("status", "global", "schedules")}})
    return out


def _technical(state):
    statuses = [row["status"] for row in phase_rows(state)]
    if state.blocked or "BLOCKED" in statuses:
        return "BLOCKED"
    if (state.status.get("P0") or {}).get("pass") is False:
        return "TECHNICAL_FAILURE_P0"
    failed = [r for r in state.units.values() if r.get("status") == "FAILED"]
    failed += [r for r in state.arms.values() if str(r.get("status", "")).startswith("FAILED")]
    return "TECHNICAL_COMPLETE_WITH_FAILED_UNITS" if failed else "TECHNICAL_COMPLETE_FOR_PHASES_RUN"


def summary(state, inputs, ledger, draft, budget, p5):
    """Status, ledger, decision draft, budget, every table and the figure index (no research decision)."""
    conditions, effects, picks, sample = p1_tables(state)
    arms, a_summary, b_checkpoints = p4_tables(state)
    freeze_rows, seed_rows, bridge, replication, replication_summary = p5_tables(state, p5)
    global_rows, p0_cases, regions, cohort_rows = p0_tables(state)
    tables = {"status": phase_rows(state), "p0_checks": global_rows + [{"check": f"case {row['case']}",
                                                                         "value": row["pass"]} for row in p0_cases],
              "regions": regions, "cohort": cohort_rows, "p1_conditions": conditions, "p1_effects": effects,
              "p1_selection": picks, "p1_sample_vs_mean": sample, "units": unit_table(state),
              "comparisons_seed11": L._comparison_rows(inputs["comparisons"]),
              "floors": floor_table(state, short=False), "p4_arms": arms, "p4_a_summary": a_summary,
              "p4_b_checkpoints": b_checkpoints, "p5_freeze": freeze_rows, "p5_seed_check": seed_rows,
              "p5_bridge": bridge, "p5_replication_summary": replication_summary,
              **{f"p5_replication_{name}": rows for name, rows in replication.items()},
              "ledger": ledger, "decision_rows": draft.get("matched_decision_rows") or [], "budget": budget}
    figures = {phase: [{"title": f["title"], "kind": f.get("kind"), "sha256": f["sha256"],
                        "file": Path(f["path"]).resolve().relative_to(state.output).as_posix()} for f in items]
               for phase, items in state.figures.items()}
    tables["figures"] = [dict(entry, phase=phase) for phase, items in figures.items() for entry in items]
    known = [f"{row['phase']}: {row['status']}" for row in tables["status"]]
    known.append(f"P4: {inputs['p4'].get('status')}; updates {inputs['p4'].get('updates')}")
    known.append(f"Freeze: {(state.locks.get('freeze') or {}).get('status', 'NOT_RUN')} "
                 f"{(state.locks.get('freeze') or {}).get('candidate') or ''}".strip())
    return {"version": "generator-diagnosis-r2-summary-v1", "run_tag": state.run_tag,
            "identity_sha256": state.identity["identity_sha256"], "session": state.session,
            "technical_status": _technical(state), "blocked": state.blocked,
            "research_decision": "PENDING_RESEARCHER_REVIEW", "final_label_draft": draft.get("final_label_draft"),
            "decision_draft": draft, "p1_context": inputs.get("p1_context"), "p1_conditions": inputs.get("p1_conditions"),
            "p4": inputs.get("p4"), "known": known, "not_known": list(UNKNOWN), "timings_seconds": state.timings,
            "figures": figures, "tables": tables}


# ------------------------------------------------------------------------------------------- html / show ----

def _limit(state):
    return int(state.cfg["figures"]["table_rows_shown"])


def html_table(rows, columns=None, limit=None):
    """HTML table; a cut table says how many rows are shown out of how many (never silently)."""
    if not rows:
        return "<p>NA — không có hàng.</p>"
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    shown = rows if limit is None else rows[:limit]
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)
    body = "".join("<tr>" + "".join(f"<td>{REP1._format(row.get(column))}</td>" for column in columns) + "</tr>"
                   for row in shown)
    count = f"<p>Đang hiển thị {len(shown)}/{len(rows)} hàng; bảng đủ trong CSV.</p>" if len(shown) < len(rows) else ""
    return (f'{count}<div style="overflow:auto;max-height:520px"><table border="1" '
            f'style="border-collapse:collapse;font-size:12px"><tr>{head}</tr>{body}</table></div>')


def phase_tables(state, phase):
    """(title, rows, columns) of one phase for the notebook and the HTML report."""
    if phase == "P0":
        global_rows, cases, regions, cohort_rows = p0_tables(state)
        return [("P0: kiểm tra toàn cục trên model thật", global_rows, None), ("P0: từng pilot", cases, None),
                ("Vùng r2 (mL; phần bị loại vì thiếu POST hợp lệ)", regions, None),
                ("Cohort đã khóa trước mọi output (xác nhận / adaptation)", cohort_rows, None)]
    if phase == "P1":
        conditions, effects, picks, sample = p1_tables(state)
        return [("P1: các điều kiện", conditions, None), ("P1: hiệu ứng (p1/effects.csv)", effects, None),
                ("P1: chọn tối đa hai can thiệp cho P3 (khóa trước P3)", picks, None),
                ("P1: đích POST sample so mean", sample, None)]
    if phase in ("P2", "P3"):
        prefix = ("B-",) if phase == "P2" else ("P3",)
        tables = [("Floor số học (raw vs V0)", floor_table(state), None)] if phase == "P2" else []
        return tables + [("So sánh seed 11 (từng pilot)", comparison_table(state, prefix), None),
                         (f"Các unit {phase}", unit_table(state, phase), None)]
    if phase == "P4":
        arms, a_summary, b_checkpoints = p4_tables(state)
        return [("P4: các nhánh", arms, None), ("P4-A: trung vị theo vùng", a_summary, None),
                ("P4-B: checkpoint fit", b_checkpoints, None),
                ("Endpoint so nhánh đối chứng (seed 11)", comparison_table(state, ("T", "U")), None),
                ("Các unit endpoint P4", unit_table(state, "P4"), None)]
    if phase == "P5":
        freeze_rows, seed_rows, bridge, replication, replication_summary = p5_tables(state)
        tables = [("Khóa candidate (seed 11)", freeze_rows, None), ("Kiểm seed", seed_rows, None),
                  ("Bridge PRE-only (DEPLOYED_ZERO)", bridge, None), ("Replication: tóm tắt", replication_summary, None)]
        tables += [(f"Replication theo bệnh nhân · {name}", rows, None) for name, rows in replication.items()]
        tables.append(("Các unit P5 (seed 22/33, bridge, replication) với nhãn track",
                       unit_table(state, "P5") + unit_table(state, "P5R"), None))
        return tables
    document = getattr(state, "summary", None) or {}
    tables = document.get("tables") or {}
    return [("Cause ledger H0–H8 (bản nháp)", tables.get("ledger") or [], None),
            ("Các hàng bảng quyết định §13 khớp nhãn (bản nháp)", tables.get("decision_rows") or [], None),
            ("Ngân sách (trajectory đã thử / trần)", tables.get("budget") or [], None)]


def report_html(state, document):
    """HTML copy of the report: charts embedded, galleries linked (they sit in figures/ beside summary*/)."""
    limit = 400
    parts = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Chẩn đoán bộ sinh I12 — vòng 2</title>',
             ('<style>body{font:14px system-ui;max-width:1500px;margin:20px auto;padding:0 14px;color:#191919}'
              'img{max-width:100%;height:auto}.note{background:#eef4fb;padding:12px}td,th{padding:2px 6px}</style>'),
             "<h1>EXP-2026-014-A1 — chẩn đoán bộ sinh I12, vòng 2 (TRAIN)</h1>",
             (f'<p class="note">Trạng thái kỹ thuật: <b>{html.escape(document["technical_status"])}</b>. Quyết định '
              "nghiên cứu: chưa gán (researcher viết decision memo). Bản nháp nhãn cuối: "
              f"<b>{html.escape(str(document.get('final_label_draft')))}</b>. ORACLE, POST_VALID và TRAIN_OBSERVED dùng "
              "thông tin hậu phẫu: chẩn đoán TRAIN, không phải PRE-only.</p>"),
             "<h2>Trạng thái các phase</h2>" + html_table(document["tables"]["status"])]
    for title, key in (("Cause ledger H0–H8 (bản nháp)", "ledger"), ("Bảng quyết định §13: các hàng khớp", "decision_rows"),
                       ("Ngân sách", "budget")):
        parts.append(f"<h2>{html.escape(title)}</h2>" + html_table(document["tables"].get(key) or []))
    for phase in L.PHASES[:-1]:
        parts.append(f"<h2>{html.escape(PHASE_HEADINGS[phase])}</h2>")
        for title, rows, columns in phase_tables(state, phase):
            parts.append(f"<h3>{html.escape(title)}</h3>" + html_table(rows, columns, limit=limit))
        for figure in state.figures.get(phase, []):
            path = Path(figure["path"])
            relative = "../" + path.resolve().relative_to(state.output).as_posix()
            parts.append(f"<h3>{html.escape(figure['title'])}</h3>")
            if figure.get("kind") == "chart" and path.is_file():
                parts.append(f'<img alt="{html.escape(figure["title"])}" src="data:image/png;base64,'
                             f'{base64.b64encode(path.read_bytes()).decode("ascii")}">')
            else:
                parts.append(f'<p><a href="{html.escape(relative)}">{html.escape(relative)}</a> (gallery PNG cạnh '
                             'thư mục summary; mở sau khi tải cả thư mục run)</p>')
    parts.append("<h2>Chưa biết / giới hạn</h2><ul>" + "".join(f"<li>{html.escape(item)}</li>"
                                                            for item in document["not_known"]) + "</ul></html>")
    return "\n".join(parts)


def _display():
    try:
        from IPython.display import HTML, Image, Markdown, display
    except ImportError:
        return None
    return HTML, Image, Markdown, display


def show_phase(state, phase):
    """Tables (with shown/total counts), then charts and galleries of one phase, directly in the notebook."""
    tools = _display()
    figures = state.figures.get(phase, [])
    tables = phase_tables(state, phase)
    if tools is None:
        for title, rows, _ in tables:
            print(f"{title}: {len(rows)} hàng")
        for figure in figures:
            print("PNG:", figure["path"])
        return
    HTML, Image, Markdown, display = tools
    display(Markdown(f"### {PHASE_HEADINGS.get(phase, phase)}"))
    status = state.status.get(phase) or {}
    if status:
        text = json.dumps(R._safe({k: v for k, v in status.items() if k not in ("global", "schedules")}),
                          ensure_ascii=False)
        display(HTML("<pre style='white-space:pre-wrap;font-size:12px'>Trạng thái: "
                     + html.escape(text[:2000]) + ("…" if len(text) > 2000 else "") + "</pre>"))
    for title, rows, columns in tables:
        display(Markdown(f"**{title}**"))
        display(HTML(html_table(rows, columns, limit=_limit(state))))
    for figure in sorted(figures, key=lambda f: f.get("kind") != "chart"):
        display(Markdown(f"**{figure['title']}**"))
        display(Image(filename=figure["path"]))


def show_all(state):
    """Status, ledger and decision draft (after summarize), then every phase's tables and figures."""
    tools = _display()
    document = getattr(state, "summary", None)
    if tools is not None:
        HTML, _, Markdown, display = tools
        if document:
            display(Markdown(f"## Trạng thái kỹ thuật: {document['technical_status']} — quyết định nghiên cứu chưa gán; "
                             f"bản nháp nhãn cuối: {document.get('final_label_draft')}"))
        else:
            display(Markdown("## Chưa có summary: chạy `summarize_diagnosis_r2(state)` để có ledger và bản nháp."))
        display(HTML(html_table(phase_rows(state))))
    for phase in L.PHASES:
        if state.figures.get(phase) or state.status.get(phase):
            show_phase(state, phase)
    if tools is not None and document:
        tools[3](tools[2]("**Chưa biết / giới hạn**\n\n" + "\n".join(f"- {item}" for item in document["not_known"])))
