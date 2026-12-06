"""Figures, tables and the gallery of EXP-2026-014-A1-GENERATOR-DIAGNOSTICS (CPU, matplotlib).

Every panel uses the same three planes through the rounded PRE-core centroid (fixed before any
diagnostic output), one [0, 1] window for images and one fixed [0, 0.3] window for absolute
error maps (brighter = larger; values above 0.3 saturate). NaN (outside the generated slab,
the crop coverage or a validity mask) has its own colour and is never drawn as dark tissue.
PNGs are shown directly in the notebook; the HTML gallery is only a copy. No number here is a
quality verdict: the research decision is left to the researcher.
"""
import base64
import html
from pathlib import Path

import numpy as np

from . import text3d_review as R
from .text3d_review_figures import _plane, _world

WINDOW = (0.0, 1.0)
ERROR_WINDOW = (0.0, 0.3)
PLANES = ("Axial", "Coronal", "Sagittal")
BAD = "#526071"
REGION_NAMES = ("lõi PRE", "fill-ramp ngoài lõi", "G ≤10 mm", "G >10 mm", "bảo tồn (ngoài F)")
REGION_COLOURS = ("#e4572e", "#f3a712", "#29bf12", "#00a5cf", "#9d4edd")
TRAIN_LABEL = "TRAIN TARGET DENOISING — ORACLE CONDITION"
SUMMARY_REGIONS = ("core", "fill_ramp", "G", "G_near", "G_far")


def world(centres, affine):
    return [float(value) for value in _world(centres, affine)]


def frame_of(slab, family):
    """A family-slab array ``[L,H,W]`` in the full frame, NaN outside the slab."""
    frame = np.full(family.core.shape, np.nan, np.float32)
    frame[family.zs] = np.asarray(slab, np.float32)
    return frame


def error(a, b):
    """|a - b| with NaN wherever either side is NaN."""
    return np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))


def _region_labels(case):
    labels = np.zeros(case.family.core.shape, np.uint8)
    for value, name in enumerate(("core", "fill_ramp", "G_near", "G_far", "preserve"), start=1):
        labels[case.full_regions[name]] = value
    return labels


# ------------------------------------------------------------------------------------------------ render ----

def render(path, rows, *, centres, spacing, title, note=""):
    """One PNG: a row per ``(label, volume or None, kind[, NA reason])``, three fixed planes per row.

    ``kind`` is ``image`` (gray, [0, 1]), ``error`` (magma, [0, 0.3]) or ``regions`` (``volume`` is
    ``(background, labels)``: the region labels over the gray background). Refuses to overwrite.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    aspects = (spacing[1] / spacing[2], spacing[0] / spacing[2], spacing[0] / spacing[1])
    lines = note.count("\n") + 1 if note else 0
    fig, axes = plt.subplots(len(rows), 3, figsize=(12.5, 2.75 * len(rows) + 0.35 * lines + 0.6), squeeze=False)
    gray = plt.get_cmap("gray").with_extremes(bad=BAD)
    magma = plt.get_cmap("magma").with_extremes(bad=BAD)
    regions = ListedColormap(REGION_COLOURS)
    norm = BoundaryNorm(np.arange(.5, len(REGION_COLOURS) + 1), len(REGION_COLOURS))
    try:
        for index, row in enumerate(rows):
            label, volume, kind = row[:3]
            reason = row[3] if len(row) > 3 else "không có dữ liệu"
            image = None
            for column, plane in enumerate(PLANES):
                ax = axes[index, column]
                ax.set_axis_off()
                ax.set_title(f"{label}\n{plane}", fontsize=8.5)
                if volume is None:
                    ax.text(.5, .5, "NA — " + str(reason), ha="center", va="center", transform=ax.transAxes,
                            fontsize=8, wrap=True)
                    continue
                if kind == "regions":
                    background, labels = volume
                    ax.imshow(np.ma.masked_invalid(_plane(background, column, centres)), origin="lower", cmap=gray,
                              vmin=WINDOW[0], vmax=WINDOW[1], aspect=aspects[column], interpolation="nearest")
                    plane_labels = _plane(labels, column, centres)
                    ax.imshow(np.ma.masked_equal(plane_labels, 0), origin="lower", cmap=regions, norm=norm,
                              alpha=.5, aspect=aspects[column], interpolation="nearest")
                    continue
                data = np.ma.masked_invalid(_plane(volume, column, centres))
                window, cmap = (ERROR_WINDOW, magma) if kind == "error" else (WINDOW, gray)
                image = ax.imshow(data, origin="lower", cmap=cmap, vmin=window[0], vmax=window[1],
                                  aspect=aspects[column], interpolation="nearest")
            if kind == "error" and image is not None:
                fig.colorbar(image, ax=axes[index, 2], fraction=.046, pad=.02)
            if kind == "regions" and volume is not None:
                axes[index, 2].legend(handles=[Patch(color=c, label=n) for c, n in zip(REGION_COLOURS, REGION_NAMES)],
                                      loc="upper right", fontsize=6.5, framealpha=.8)
        fig.suptitle(title, fontsize=11)
        if note:
            fig.text(.5, .004, note, ha="center", va="bottom", fontsize=8)
        bottom = min(.25, (.35 * lines + .15) / (2.75 * len(rows) + .35 * lines + .6))
        fig.tight_layout(rect=(0, bottom, 1, 1 - .5 / (2.75 * len(rows) + .6)))
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=100)
    finally:
        plt.close(fig)
    return {"path": str(path), "sha256": R._sha(path), "title": title, "rows": [row[0] for row in rows],
            "slices_zyx": list(centres), "window": list(WINDOW), "error_window": list(ERROR_WINDOW)}


def _note(*parts):
    return "\n".join(parts)


def _common(case):
    return {"centres": case.centres, "spacing": case.family.spacing}


def _where(case):
    return f"mặt cắt PRE ZYX {case.centres} / RAS mm {[round(v, 1) for v in case.world]}"


# ---------------------------------------------------------------------------------------------- figures ----

def d0a_figures(cases, folder):
    """D0a: PRE, regions, the fill initializer and each saved parent unit with |output - PRE| (no POST)."""
    figures = []
    for case in cases:
        pre = case.arrays["pre_image"]
        labels = _region_labels(case)
        for scenario in case.scenarios:
            unit = case.units.get(("I12", scenario))
            loaded = isinstance(unit, dict)
            reason = unit if isinstance(unit, str) else "thiếu output đã lưu"
            rows = [("PRE thật", pre, "image"), ("Vùng đo cố định (theo PRE)", (pre, labels), "regions"),
                    ("Khởi tạo PRE-fill F0 (chưa sinh)", case.family.source, "image"),
                    ("I12 parent RAW", unit["raw_image"] if loaded else None, "image", reason),
                    ("I12 parent COMPOSED", unit["image"] if loaded else None, "image", reason),
                    ("|RAW − PRE|", error(unit["raw_image"], pre) if loaded else None, "error", reason),
                    ("|COMPOSED − PRE|", error(unit["image"], pre) if loaded else None, "error", reason)]
            title = f"D0a | {case.alias} | {scenario} | output parent đã lưu so PRE (CPU, chưa nạp model)"
            note = _note(_where(case) + "; ảnh [0,1], lỗi [0,0.3].",
                         "G = vùng trong F mà initializer giữ nguyên PRE; thay đổi ở G là số đọc, không phải vi phạm.",
                         "Không dùng POST ở D0a. Hai ca TRAIN, một seed; không kết luận lâm sàng.")
            figures.append(render(Path(folder) / f"{case.alias}_{scenario}.png", rows, title=title, note=note,
                                  **_common(case)))
            off, on = case.units.get(("TV_off", scenario)), case.units.get(("TV_on", scenario))
            if isinstance(off, dict) or isinstance(on, dict):
                rows = [("z-TV OFF RAW (tái sinh cùng recipe)", off["raw_image"] if isinstance(off, dict) else None,
                         "image", off if isinstance(off, str) else "NA"),
                        ("z-TV ON RAW", on["raw_image"] if isinstance(on, dict) else None, "image",
                         on if isinstance(on, str) else "NA"),
                        ("|OFF − I12 parent| RAW (độ dao động tái sinh)",
                         error(off["raw_image"], unit["raw_image"]) if isinstance(off, dict) and loaded else None,
                         "error", "thiếu một trong hai")]
                figures.append(render(Path(folder) / f"{case.alias}_{scenario}_ztv_reference.png", rows,
                                      title=f"Tham khảo z-TV cũ | {case.alias} | {scenario} — không thuộc cặp nguyên nhân",
                                      note=_note(_where(case), "Chỉ để đối chiếu; D3 chạy z-TV OFF."), **_common(case)))
    return figures


def d1_figures(case, frames, folder):
    """D1: the seven representation stages and their error maps, same planes and windows."""
    images = [("P0: POST thật trên lưới export", frames["P0"], "image"),
              ("P1: P0 → lưới model → về frame (không VAE)", frames["P1"], "image"),
              ("V0: VAE(POST) mean → decode", frames["V0"], "image"),
              ("V1: VAE(POST) posterior sample cố định → decode", frames["V1"], "image"),
              ("F0: PRE-fill (khởi tạo)", frames["F0"], "image"),
              ("F1: F0 → lưới model → về frame", frames["F1"], "image"),
              ("FV0: VAE(F0) mean → decode (không UNet)", frames["FV0"], "image")]
    errors = [("|P1 − P0| (lưới làm việc)", error(frames["P1"], frames["P0"]), "error"),
              ("|V0 − P1| (VAE mean)", error(frames["V0"], frames["P1"]), "error"),
              ("|V1 − P1| (VAE sample)", error(frames["V1"], frames["P1"]), "error"),
              ("|F1 − F0| (lưới, nhánh fill)", error(frames["F1"], frames["F0"]), "error"),
              ("|FV0 − F1| (VAE, nhánh fill)", error(frames["FV0"], frames["F1"]), "error"),
              ("|FV0 − PRE| (nền codec cho D0a)", error(frames["FV0"], frames["PRE"]), "error")]
    note = _note(_where(case) + "; NaN = ngoài lát/crop của roundtrip.",
                 "POST thật dùng làm tham chiếu biểu diễn; V0/V1 chứa đáp án POST, không phải mốc deployable.")
    return [render(Path(folder) / f"{case.alias}_images.png", images, title=f"D1 | {case.alias} | các nấc biểu diễn",
                   note=note, **_common(case)),
            render(Path(folder) / f"{case.alias}_errors.png", errors, title=f"D1 | {case.alias} | bản đồ lỗi",
                   note=note, **_common(case))]


def d2_figures(case, frames, gallery, d2, folder):
    """D2: target, copy controls and decoded x0 at each timestep (gallery seed), CFG rows kept apart."""
    figures, family = [], case.family
    seed = d2["gallery_seed"]
    for scale in d2["guidance"]:
        rows = [("Target V1 decoded (đích TRAIN)", frames["V1"], "image"), ("POST thật P0", frames["P0"], "image"),
                ("copy-PRE: VAE(PRE) decode", frames["PRE_VAE"], "image"),
                ("copy-fill: FV0 decode", frames["FV0"], "image")]
        errors = []
        for timestep in d2["timesteps"]:
            slab = gallery.get(f"x0_t{timestep}_cfg{scale:g}")
            frame = frame_of(slab, family) if slab is not None else None
            rows.append((f"x0_hat t={timestep}", frame, "image", "điều kiện lỗi, xem conditions.csv"))
            errors.append((f"|x0_hat t={timestep} − V1 decoded|",
                           error(frame, frames["V1"]) if frame is not None else None, "error", "NA"))
        note = _note(f"{TRAIN_LABEL}: SDF TRAIN_OBSERVED, prompt cờ TRAIN; một bước dự đoán, không phải sampling PRE-only.",
                     f"Seed nhiễu {seed} (gallery cố định); mọi seed trong conditions.csv/images.csv. " + _where(case))
        figures.append(render(Path(folder) / f"{case.alias}_cfg{scale:g}.png", rows + errors,
                              title=f"D2 | {case.alias} | CFG {scale:g} | {TRAIN_LABEL}", note=note, **_common(case)))
    zero = [(f"epsilon=0: x0 = z_t/sqrt(abar), t={t}",
             frame_of(gallery[f"zero_t{t}"], family) if f"zero_t{t}" in gallery else None, "image", "NA")
            for t in d2["timesteps"]]
    figures.append(render(Path(folder) / f"{case.alias}_epsilon0_sanity.png", zero,
                          title=f"D2 | {case.alias} | đối chứng phụ epsilon=0 (sanity, không phải ngưỡng chất lượng)",
                          note=_note(TRAIN_LABEL, _where(case)), **_common(case)))
    return figures


def d3_figures(case, units, frames, d3, folder):
    """D3: real PRE/POST, the initializers and FILL vs ORACLE_INIT raw/composed per CFG; snapshots; replay."""
    figures, family = [], case.family

    def get(name, view="raw"):
        unit = units.get(name)
        return None if unit is None else frame_of(unit[view], family)

    q0 = get("Q0")
    for scale in d3["guidance"]:
        fill, oracle = f"FILL_cfg{scale:g}", f"ORACLE_INIT_cfg{scale:g}"
        rows = [("PRE thật", case.arrays["pre_image"], "image"), ("POST thật (tham khảo)", frames["P0"], "image"),
                ("PRE-fill F0", family.source, "image"), ("FV0: VAE(F0), không UNet", get("FV0"), "image"),
                ("Q0: decode initializer ORACLE_INIT, không UNet", q0, "image", case.oracle_record["status"]),
                ("FILL RAW", get(fill), "image", "BLOCKED/FAILED"),
                ("ORACLE_INIT RAW (oracle, không deployable)", get(oracle), "image", "BLOCKED/FAILED/NA"),
                ("FILL COMPOSED", get(fill, "composed"), "image", "BLOCKED/FAILED"),
                ("ORACLE_INIT COMPOSED", get(oracle, "composed"), "image", "BLOCKED/FAILED/NA"),
                ("|FILL RAW − ORACLE_INIT RAW|",
                 error(get(fill), get(oracle)) if get(fill) is not None and get(oracle) is not None else None,
                 "error", "thiếu một nhánh")]
        note = _note(f"SDF TRAIN_OBSERVED (có thông tin hậu phẫu, chỉ chẩn đoán TRAIN); CFG {scale:g}; seed "
                     f"{d3['seed']}; z-TV OFF.",
                     f"Oracle: {case.oracle_record['status']}; chỉ cell chèn được mới mang POST; neo ngoài vùng sửa giống FILL.",
                     _where(case))
        figures.append(render(Path(folder) / f"{case.alias}_cfg{scale:g}.png", rows,
                              title=f"D3 | {case.alias} | FILL vs ORACLE_INIT | CFG {scale:g}", note=note,
                              **_common(case)))
        snapshot_rows = []
        for name, label in ((fill, "FILL"), (oracle, "ORACLE_INIT")):
            unit = units.get(name)
            for step, snap in (unit or {}).get("snapshots", {}).items():
                snapshot_rows.append((f"{label} x0_hat bước {step} (t={snap['timestep']})",
                                      frame_of(snap["raw"], family), "image"))
            snapshot_rows.append((f"{label} RAW cuối", get(name), "image", "BLOCKED/FAILED/NA"))
        figures.append(render(Path(folder) / f"{case.alias}_snapshots_cfg{scale:g}.png", snapshot_rows,
                              title=f"D3 | {case.alias} | x0_hat sạch đã decode (đầu/giữa/cuối) | CFG {scale:g}",
                              note=_note("Snapshot = pred_original_sample của đúng scheduler.step, trước neo; không chọn bước đẹp.",
                                         _where(case)), **_common(case)))
    replay = f"REPLAY_DEPLOYED_ZERO_cfg{d3['replay_guidance']:g}"
    parent = case.units.get(("I12", "zero"))
    parent_raw = parent["raw_image"] if isinstance(parent, dict) else None
    rows = [("Parent I12 zero RAW (đã lưu)", parent_raw, "image", parent if isinstance(parent, str) else "NA"),
            ("Tái lập DEPLOYED_ZERO RAW (runtime này)", get(replay), "image", "FAILED"),
            ("|tái lập − parent| RAW", error(get(replay), parent_raw) if parent_raw is not None and get(replay) is not None
             else None, "error", "thiếu một bên")]
    figures.append(render(Path(folder) / f"{case.alias}_replay_reference.png", rows,
                          title=f"Tham khảo | {case.alias} | tái lập parent (DEPLOYED_ZERO, CFG "
                                f"{d3['replay_guidance']:g}, z-TV OFF)",
                          note=_note("Không yêu cầu bit-identical giữa runtime/batch; sai lệch được đo trong d3.json.",
                                     _where(case)), **_common(case)))
    return figures


# ----------------------------------------------------------------------------------------------- tables ----

def _status(row):
    if row is None:
        return "NA"
    status = row.get("status") or ""
    return status if status not in ("NA", "") else "NA: " + str(row.get("na_reason") or "")


def d0a_table(cases):
    """One row per (case, source, scenario, view) with MAE/SSIM on core, fill ramp, G, G near/far."""
    out = []
    for case in cases:
        rows = case.results.get("D0a", {}).get("rows", []) + case.results.get("D1", {}).get("codec_rows", [])
        groups = {}
        for row in rows:
            groups.setdefault((row["case"], row["source"], row["scenario"], row["view"]), {})[row["region"]] = row
        for (alias, source, scenario, view), regions in groups.items():
            item = {"case": alias, "source": source, "scenario": scenario, "view": view}
            if "all" in regions:
                item["status"] = _status(regions["all"])
            for region in SUMMARY_REGIONS:
                row = regions.get(region)
                item[f"mae_{region}"] = None if row is None else row.get("mae")
                item[f"ssim_{region}"] = None if row is None else row.get("ssim")
                item[f"status_{region}"] = _status(row) if row is not None else item.get("status", "NA")
            out.append(item)
    return out


def volume_table(cases):
    out = []
    for case in cases:
        record, volumes = case.region_record, case.region_record["volumes_ml"]
        oracle, train = case.oracle_record, case.train_record
        out.append({"case": case.alias, "PRE_core_ml": record["frame_ml"]["PRE_core"],
                    "F_inside_ml": volumes["F"], "core_ml": volumes["core"], "fill_ramp_ml": volumes["fill_ramp"],
                    "G_ml": volumes["G"], "G_near_ml": volumes["G_near"], "G_far_ml": volumes["G_far"],
                    "G_over_F": record["ratios"]["G_over_F_inside"],
                    "fill_footprint_frame_ml": record["frame_ml"]["fill_footprint_frame"],
                    "oracle_status": oracle["status"], "oracle_missing_cell_fraction": oracle["missing_cell_fraction"],
                    "oracle_F_fraction_inserted": oracle["F_fraction_in_inserted_support"],
                    "oracle_core_fraction_inserted": oracle["PRE_core_fraction_in_inserted_support"],
                    "train_observed": train["status"], "anchor_provisional": train.get("anchor_provisional"),
                    "R_train_outside_F_fraction": train.get("R_train_outside_F_fraction"),
                    "sdf_differing_cell_fraction": (case.sdf_difference or {}).get("differing_fraction"),
                    "train_flag": case.train_flag, "declared_flag": case.declared_flag})
    return out


def exposure_table(state):
    out = []
    for stage, record in (state.exposure or {}).items():
        out.append({"stage": stage, "status": record["status"], "evidence": record["evidence"],
                    "reason": record.get("reason", "")})
    for case in state.cases.values():
        for where, summary in case.exposure_summary.items():
            for stage in ("k1", "i12"):
                for key, count in sorted(summary[stage].items()):
                    out.append({"stage": stage.upper(), "case": case.alias, "slices": where, "group|rET": key,
                                "slice_count": count})
    return out


def d1_table(cases):
    out = []
    for case in cases:
        for row in case.results.get("D1", {}).get("rows", []):
            if row["region"] in ("core", "fill_ramp", "G", "G_near", "G_far", "F", "preserve"):
                out.append({key: row.get(key) for key in ("case", "pred", "ref", "region", "mae", "ssim", "status",
                                                           "support_fraction", "detail_yx_ratio", "roughness_z_ratio")})
    return out


def decode_table(cases):
    out = []
    for case in cases:
        record = case.results.get("D1", {}).get("record", {})
        for name, stats in record.get("decode", {}).items():
            for scope in ("all", "region"):
                value = stats.get(scope) or {}
                out.append({"case": case.alias, "latent": name, "scope": "crop" if scope == "all" else "F (grid)",
                            **{key: value.get(key) for key in ("pre_clamp_min", "pre_clamp_max",
                                                               "fraction_below_0", "fraction_above_1")}})
    return out


def d2_table(cases):
    keys = ("case", "timestep", "noise_seed", "guidance", "status", "alpha_bar", "snr", "known_noise_relative_l2",
            "known_noise_pass", "epsilon_mse_whole_crop", "x0_mse_core", "x0_mse_G", "x0_mse_F",
            "zero_x0_mse_core", "x0_over_zero_core", "x0_over_zero_G", "copy_PRE_x0_mse_core",
            "copy_fill_x0_mse_core", "copy_PRE_x0_mse_G", "copy_fill_x0_mse_G", "cfg_diff_rms_core",
            "cfg_diff_rms_G", "cfg_diff_rms_whole_crop", "cfg_amplified_rms_whole_crop", "error")
    return [{key: row.get(key) for key in keys} for case in cases for row in case.results.get("D2", {}).get("rows", [])]


def d2_image_table(cases, seeds):
    out = []
    for case in cases:
        groups = {}
        for row in case.results.get("D2", {}).get("image_rows", []):
            if row["region"] in ("core", "G", "F") and row["reference"] in ("V1_decoded", "P1"):
                key = (row["case"], row["timestep"], row["guidance"], row["reference"], row["region"])
                groups.setdefault(key, {})[row["noise_seed"]] = row
        for (alias, timestep, guidance, reference, region), by_seed in groups.items():
            item = {"case": alias, "timestep": timestep, "guidance": guidance, "reference": reference,
                    "region": region}
            for seed in seeds:
                row = by_seed.get(seed)
                item[f"mae_seed{seed}"] = None if row is None else row.get("mae")
                item[f"ssim_seed{seed}"] = None if row is None else row.get("ssim")
            out.append(item)
    return out


def d3_table(cases):
    out = []
    for case in cases:
        for row in case.results.get("D3", {}).get("rows", []):
            if row.get("phase") != "D3" or row["region"] not in (
                    "inserted_support", "inserted_support_core", "core", "G", "F", "preserve"):
                continue
            out.append({key: row.get(key) for key in ("case", "unit", "guidance", "condition", "initializer", "view",
                                                       "reference", "region", "mae", "ssim", "status",
                                                       "support_fraction", "detail_yx_ratio", "roughness_z_ratio")})
    return out


def d3_snapshot_table(cases):
    out = []
    for case in cases:
        for row in case.results.get("D3", {}).get("rows", []):
            if row.get("phase") == "D3_snapshot":
                out.append({key: row.get(key) for key in ("case", "unit", "step", "timestep", "reference", "region",
                                                           "mae", "ssim", "status")})
    return out


def d3_unit_table(cases):
    out = []
    for case in cases:
        for name, record in case.results.get("D3", {}).get("records", {}).items():
            history = record.get("historical_core") or {}
            out.append({"case": case.alias, "unit": name, "status": record.get("status"),
                        "batch": record.get("batch"), "condition": record.get("condition"),
                        "preserve_max": record.get("preserve_max"),
                        "preserve_within_1e-6": record.get("preserve_within_1e-6"),
                        "historical_core_mae_raw": (history.get("raw") or {}).get("mae"),
                        "historical_core_ssim_raw": (history.get("raw") or {}).get("ssim"),
                        "historical_core_mae_composed": (history.get("composed") or {}).get("mae"),
                        "historical_core_ssim_composed": (history.get("composed") or {}).get("ssim"),
                        "reason": record.get("na_reason") or record.get("error")})
    return out


def status_table(state):
    out = []
    for phase, cases in state.status.items():
        for alias, value in cases.items():
            out.append({"phase": phase, "case": alias, "status": value.get("status"),
                        "detail": {key: item for key, item in value.items() if key != "status"}})
    return out


UNKNOWN = (
    "Hai ca TRAIN, một posterior sample mỗi ca, một seed sampling: không CI, không tổng quát hóa, không PROMOTE.",
    "TRAIN_OBSERVED và ORACLE_INIT dùng thông tin hậu phẫu: chẩn đoán TRAIN, không phải kết quả PRE-only.",
    "Oracle ở mức latent: receptive field của encoder VAE có thể mang thông tin POST lân cận vào cell được chèn.",
    "Inference fp32 trong khi I12 train với autocast bf16; không áp tolerance fp32 cho forward bf16.",
    ("Exposure: K1 chỉ đối chiếu được số lượt theo pool từng bệnh nhân (record không có digest); "
     "phần cavity_ref của tally I12 không tính lại. Lịch sử pretraining trước K1 không biết."),
    "Snapshot x0 và ảnh cuối chỉ là ảnh; không có ngưỡng lâm sàng (SSIM, độ tối khoang) trong card.",
    ("Quyết định nghiên cứu (DIAGNOSTIC_SIGNAL / INCONCLUSIVE / TECHNICAL_FAILURE / BLOCKED) do researcher gán "
     "sau khi đọc ảnh, số và đối chứng theo bảng mục 10 của card."),
)


def summary(state):
    """Status, fixed tables and what is and is not known; no automatic research decision."""
    cases = list(state.cases.values())
    statuses = [value.get("status") for phase in state.status.values() for value in phase.values()]
    technical = ("BLOCKED" if state.blocked or "BLOCKED" in statuses else
                 "TECHNICAL_FAILURE" if any(s and s.startswith("FAILED") for s in statuses) else
                 "TECHNICAL_COMPLETE_WITH_FAILED_CONDITIONS" if "COMPLETE_WITH_FAILURES" in statuses else
                 "TECHNICAL_COMPLETE")
    tables = {"status": status_table(state), "volumes": volume_table(cases), "exposure": exposure_table(state),
              "d0a": d0a_table(cases), "d1": d1_table(cases), "d1_decode": decode_table(cases),
              "d2_conditions": d2_table(cases),
              "d2_images": d2_image_table(cases, state.cfg["d2"]["noise_seeds"]),
              "d3": d3_table(cases), "d3_snapshots": d3_snapshot_table(cases), "d3_units": d3_unit_table(cases)}
    known = [f"{row['phase']} {row['case']}: {row['status']}" for row in tables["status"]]
    known += [f"Exposure {name}: {record['status']}" for name, record in (state.exposure or {}).items()]
    known += [f"{case.alias}: oracle {case.oracle_record['status']}, TRAIN_OBSERVED {case.train_status}"
              for case in cases]
    return {"version": "generator-diagnostics-summary-v1", "run_tag": state.run_tag,
            "identity_sha256": state.identity["identity_sha256"], "technical_status": technical,
            "blocked": state.blocked, "research_decision": "PENDING_RESEARCHER_REVIEW",
            "known": known, "not_known": list(UNKNOWN), "timings_seconds": state.timings,
            "figures": {phase: [{key: figure[key] for key in ("title", "sha256", "rows")} | {
                "file": Path(figure["path"]).resolve().relative_to(state.output).as_posix()} for figure in figures]
                for phase, figures in state.figures.items()},
            "tables": tables}


# ------------------------------------------------------------------------------------------ html / show ----

def _format(value, digits=4):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if abs(value) >= 1e-3 or value == 0 else f"{value:.2e}"
    if isinstance(value, dict):
        return html.escape(str(R._safe(value)))
    return html.escape(str(value))


def html_table(rows, columns=None, limit=None):
    if not rows:
        return "<p>NA — không có hàng.</p>"
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    shown = rows if limit is None else rows[:limit]
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)
    body = "".join("<tr>" + "".join(f"<td>{_format(row.get(column))}</td>" for column in columns) + "</tr>"
                   for row in shown)
    more = "" if limit is None or len(rows) <= limit else f"<p>… {len(rows) - limit} hàng nữa trong CSV.</p>"
    return f'<div style="overflow:auto"><table border="1" style="border-collapse:collapse;font-size:12px">' \
           f"<tr>{head}</tr>{body}</table></div>{more}"


SECTIONS = (
    ("D0a", "D0a — output parent đã lưu so PRE, trước GPU", ("volumes", "exposure", "d0a")),
    ("D1", "D1 — tiền xử lý và VAE (mốc codec FV0 bổ sung vào bảng D0a)", ("d1", "d1_decode")),
    ("D2", "D2 — " + TRAIN_LABEL, ("d2_conditions", "d2_images")),
    ("D3", "D3 — khởi tạo FILL vs ORACLE_INIT, snapshot và tái lập parent", ("d3_units", "d3", "d3_snapshots")),
)


def gallery_html(state, document):
    parts = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Chẩn đoán bộ sinh I12</title>',
             ('<style>body{font:14px system-ui;max-width:1500px;margin:20px auto;padding:0 14px}'
              'img{width:100%;height:auto}.note{background:#eef4fb;padding:12px}</style>'),
             "<h1>EXP-2026-014-A1 — chẩn đoán bộ sinh I12 (TRAIN, inference)</h1>",
             (f'<p class="note">Trạng thái kỹ thuật: <b>{html.escape(document["technical_status"])}</b>. '
              "Quyết định nghiên cứu: chưa gán (researcher đọc ảnh, số và đối chứng). Hai ca TRAIN, một seed; "
              "oracle và TRAIN_OBSERVED dùng thông tin hậu phẫu.</p>"),
             "<h2>Trạng thái</h2>" + html_table(document["tables"]["status"])]
    for phase, heading, names in SECTIONS:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        for name in names:
            parts.append(f"<h3>{html.escape(name)}</h3>" + html_table(document["tables"].get(name, []), limit=400))
        for figure in state.figures.get(phase, []):
            raw = Path(figure["path"]).read_bytes()
            parts.append(f"<h3>{html.escape(figure['title'])}</h3><img alt=\"{html.escape(figure['title'])}\" "
                         f"src=\"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}\">")
    parts.append("<h2>Chưa biết / giới hạn</h2><ul>" + "".join(f"<li>{html.escape(item)}</li>"
                                                            for item in document["not_known"]) + "</ul></html>")
    return "\n".join(parts)


def _display():
    try:
        from IPython.display import HTML, Image, Markdown, display
    except ImportError:
        return None
    return HTML, Image, Markdown, display


def _show(figures, tables=(), heading=None):
    tools = _display()
    if tools is None:
        for figure in figures:
            print("PNG:", figure["path"])
        return
    HTML, Image, Markdown, display = tools
    if heading:
        display(Markdown(f"### {heading}"))
    for title, rows, columns in tables:
        display(Markdown(f"**{title}**"))
        display(HTML(html_table(rows, columns, limit=200)))
    for figure in figures:
        display(Markdown(f"**{figure['title']}**"))
        display(Image(filename=figure["path"]))


def show_d0a(state):
    cases = list(state.cases.values())
    rows = [row for row in d0a_table(cases) if row["source"] != "FV0_codec_D1"]
    columns = ["case", "source", "scenario", "view"] + [f"mae_{r}" for r in SUMMARY_REGIONS] + [
        "ssim_G", "status_G", "status_G_near", "status_G_far"]
    _show(state.figures.get("D0a", []),
          [("Thể tích vùng cố định (mL) và coverage oracle/TRAIN_OBSERVED", volume_table(cases), None),
           ("Exposure K1/I12 (lượt bốc cho loss, không phải số lần model đã thấy)", exposure_table(state), None),
           ("D0a: MAE/SSIM output parent so PRE (G = F giữ PRE ở initializer)", rows, columns)],
          heading="D0a — trước khi nạp model")


def show_phase(state, phase):
    cases = list(state.cases.values())
    tables = {"D1": [("D1: các cặp nấc biểu diễn", d1_table(cases), None),
                     ("D1: decode trước clamp", decode_table(cases), None),
                     ("D0a + mốc codec FV0", d0a_table(cases), None)],
              "D2": [("D2: điều kiện (mọi seed)", d2_table(cases), None)],
              "D3": [("D3: các unit", d3_unit_table(cases), None)]}.get(phase, [])
    _show(state.figures.get(phase, []), tables, heading=phase)


def show_all(state):
    document = getattr(state, "summary", None) or summary(state)
    tools = _display()
    if tools is not None:
        HTML, _, Markdown, display = tools
        display(Markdown(f"## Trạng thái kỹ thuật: {document['technical_status']} — quyết định nghiên cứu chưa gán"))
        display(HTML(html_table(document["tables"]["status"])))
    for phase, heading, names in SECTIONS:
        _show(state.figures.get(phase, []), [(name, document["tables"].get(name, []), None) for name in names],
              heading=heading)
    if tools is not None:
        tools[3](tools[2]("**Chưa biết / giới hạn**\n\n" + "\n".join(f"- {item}" for item in document["not_known"])))
