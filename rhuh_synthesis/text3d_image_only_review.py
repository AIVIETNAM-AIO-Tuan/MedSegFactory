"""CPU-only evidence report for the matched I12 image-only continuation.

Reads completed arrays, never model weights. Real POST comparisons describe
two TRAIN cases and do not identify a hypothetical surgical outcome. I12 has
no generated mask: segmentation Dice/FP are explicitly unavailable.
"""
import base64
import csv
import html
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from . import text3d_review as R
from .evaluation import roi_mae, roi_ssim
from .text3d_review_figures import _plane, _world
from .working_grid import image_back

_NO_MASK = "image_only_no_generated_mask"
_VIEWS = ("raw", "composed")


def _write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(R._safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)


def _run(run_dir):
    run = Path(run_dir).resolve()
    cfg, identity, original = (R._read(run/name) for name in ("config.json", "identity.json", "report.json"))
    raw_identity = {key: value for key, value in identity.items() if key != "identity_sha256"}
    if (cfg.get("version") != "text3d-image-only-v1" or identity.get("version") != cfg["version"]
            or identity.get("config") != cfg or identity.get("identity_sha256") != R._json_hash(raw_identity)
            or original.get("identity_sha256") != identity["identity_sha256"]
            or cfg["training"]["arms"] != ["I12"]
            or cfg["generation"]["scenario_ids"] != ["zero", "requested"]):
        raise ValueError("I12 completed run config/identity/report binding differs")
    return run, cfg, identity, original


def _file_hashes(value, prefix=""):
    """Flatten saved-file maps, retaining their relative filenames."""
    result = {}
    if not isinstance(value, dict):
        return result
    for key, child in value.items():
        if isinstance(child, str) and len(child) == 64:
            result[prefix+key] = child
        elif isinstance(child, dict):
            result.update(_file_hashes(child, prefix))
    return result


def _nifti(folder, name, expected, affine, meta):
    path = folder/"nifti"/name
    hashes = _file_hashes(meta.get("saved", {}))
    expected_hash = hashes.get("nifti/"+name, hashes.get(name))
    if expected_hash is None or R._sha(path) != expected_hash:
        raise ValueError(name+": missing or mismatched saved NIfTI binding")
    nii = nib.load(path)
    array = np.asarray(nii.dataobj).transpose(2, 1, 0)
    if (not np.array_equal(array, expected, equal_nan=True)
            or not np.allclose(nii.affine, affine, rtol=0, atol=1e-5)
            or nii.header.get_xyzt_units()[0] != "mm"
            or int(nii.header["qform_code"]) == 0 or int(nii.header["sform_code"]) == 0
            or not np.allclose(nii.get_qform(), affine, rtol=0, atol=1e-5)
            or not np.allclose(nii.get_sform(), affine, rtol=0, atol=1e-5)):
        raise ValueError(name+": authoritative array/affine/mm readback differs")
    return expected_hash


def _unit(folder, alias, scenario, case, expected_meta):
    meta, geometry = R._read(folder/"generation.json"), R._read(folder/"geometry.json")
    family, cfg = case["family"], case["cfg"]
    if (meta != expected_meta or meta.get("status") != "COMPLETE" or meta.get("arm") != "I12"
            or meta.get("case") != alias or meta.get("scenario") != scenario
            or meta.get("source_npz_sha256") != case["source_sha256"]
            or meta.get("family_sha256") != family.sha256()
            or meta.get("command") != case["commands"][scenario]
            or ("seed" in meta and meta["seed"] != cfg["generation"]["seed"])):
        raise ValueError("I12 unit command/source/family/report binding differs")
    if (geometry.get("array_axes") != "ZYX" or geometry.get("envelope_sha256") != family.sha256()
            or geometry.get("frame_shape_zyx") != list(family.core.shape)
            or geometry.get("slab_start") != family.start or geometry.get("slab_count") != family.slices
            or not np.array_equal(geometry["frame_affine_xyz_to_ras"], family.frame_affine)):
        raise ValueError("I12 frame/slab differs from the reconstructed PRE family")
    mapping = np.diag([family.crop["pixel_mm"], family.crop["pixel_mm"], 1., 1.])
    mapping[:3, 3] = [family.crop["axes"][1]["start"]+.5*family.crop["pixel_mm"]-.5,
                      family.crop["axes"][0]["start"]+.5*family.crop["pixel_mm"]-.5, family.start]
    raw_affine = family.frame_affine@mapping
    if not np.allclose(geometry["raw_grid_affine_xyz_to_ras"], raw_affine, rtol=0, atol=1e-8):
        raise ValueError("I12 raw-grid affine differs from crop/slab")
    required = {"raw.npz", "composed.npz", "context.npz"}
    if not required.issubset(geometry["files"]):
        raise ValueError("I12 authoritative array hashes are incomplete")
    for name, digest in geometry["files"].items():
        if name not in required or R._sha(folder/name) != digest:
            raise ValueError("I12 authoritative array hash differs: "+name)
    with np.load(folder/"context.npz", allow_pickle=False) as archive:
        source = archive["source"]
    if not np.array_equal(source, family.source):
        raise ValueError("I12 saved initializer differs from PRE-only family source")
    with np.load(folder/"raw.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"images"}:
            raise ValueError("I12 raw must contain MRI images only, no mask/label outputs")
        raw_grid = archive["images"].copy()
    with np.load(folder/"composed.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"image", "validity"}:
            raise ValueError("I12 composed must contain MRI and validity only")
        image, valid = archive["image"].copy(), archive["validity"].copy()
    expected_shape = (family.slices, *family.core.shape[1:])
    if (raw_grid.dtype.kind != "f" or raw_grid.shape != (family.slices, family.crop["out_px"], family.crop["out_px"])
            or not np.isfinite(raw_grid).all() or image.shape != expected_shape or valid.shape != expected_shape
            or not np.isfinite(image).all() or not np.isin(valid, (0, 1)).all()
            or not np.array_equal(valid.astype(bool), family.coverage[family.zs])):
        raise ValueError("I12 raw/composed shape/finite/U contract differs")
    full, validity = family.source.copy(), np.zeros(family.core.shape, bool)
    full[family.zs], validity[family.zs] = image, valid.astype(bool)
    raw = np.full(family.core.shape, np.nan, np.float32)
    raw[family.zs] = image_back(raw_grid, family.crop, family.core.shape[1:])
    checked = {"raw_mri.nii.gz": _nifti(folder, "raw_mri.nii.gz", raw_grid, raw_affine, meta),
               "composed_mri.nii.gz": _nifti(folder, "composed_mri.nii.gz", full, family.frame_affine, meta),
               "validity.nii.gz": _nifti(folder, "validity.nii.gz", validity, family.frame_affine, meta)}
    return {"image": full, "raw_image": raw, "validity": validity,
            "bindings": {"geometry_sha256": R._sha(folder/"geometry.json"),
                         "generation_sha256": R._sha(folder/"generation.json"),
                         "arrays": geometry["files"], "nifti": checked}}


def _family_checks(parent, family, scenarios):
    saved = R._read(parent/"family.json")
    exports = saved.pop("exports", None)
    if saved != family.record():
        raise ValueError("I12 saved family differs from reconstructed PRE-only conditions")
    if (not isinstance(exports, dict) or exports.get("file") != "family_geometry.npz"
            or exports.get("array_axes") != "ZYX" or exports.get("sdf_latent_axes") != "ZCHW"
            or R._sha(parent/exports["file"]) != exports["sha256"]):
        raise ValueError("I12 exported family geometry binding/axes differ")
    expected = {"F": family.field, "weight": family.weight, "source": family.source,
                "U": family.coverage, "core": family.core, "support": family.support}
    for name in scenarios:
        expected["R_"+name] = family.conditions[name].R_valid
        expected["sdf_latent_"+name] = family.latent[name]
    with np.load(parent/exports["file"], allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(expected) or exports.get("keys") != sorted(expected):
            raise ValueError("I12 exported family keys differ")
        for name, value in expected.items():
            if not np.array_equal(archive[name], value):
                raise ValueError("I12 exported family array differs: "+name)
    return {"family_json_sha256": R._sha(parent/"family.json"),
            "family_geometry_npz_sha256": exports["sha256"]}


def _case(run, cfg, identity, original, dataset_root, repo_root, alias):
    cpu_cfg = R.load_cpu_config(repo_root=repo_root)
    source = R.training_sources(dataset_root, cpu_cfg)[alias]
    actual = R._sha(source)
    if (identity["source_exports"][alias]["npz_sha256"] != actual
            or R._read(source.with_suffix(".json"))["npz_sha256"] != actual):
        raise ValueError("I12 TRAIN source differs from identity/sidecar")
    names = (*R.PRE_KEYS, "post_image", "post_foreground", "post_support")
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in names}
    shape, affine = arrays["pre_image"].shape, arrays["frame_affine"]
    if (len(shape) != 3 or any(arrays[key].shape != shape for key in names if key != "frame_affine")
            or not np.isfinite(arrays["pre_image"]).all() or not np.isfinite(arrays["post_image"]).all()
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-7)
            or (np.diag(affine[:3, :3]) <= 0).any()):
        raise ValueError("I12 source does not share the axis-aligned registered RAS frame")
    flag = cfg["generation"]["patients"][alias]["ret_flag"]
    family, commands = R._family(arrays, cfg, flag, cfg["generation"]["command_text"][alias])
    parent = run/"generation/I12"/alias
    family_bindings = _family_checks(parent, family, cfg["generation"]["scenario_ids"])
    case = {"alias": alias, "cfg": cfg, "arrays": arrays, "family": family, "commands": commands,
            "source_sha256": actual, "units": {}, "unit_errors": {}, "family_bindings": family_bindings}
    records = {(row["case"], row["scenario"]): row for row in original.get("generation", []) if row.get("arm") == "I12"}
    for scenario in cfg["generation"]["scenario_ids"]:
        try:
            if (alias, scenario) not in records:
                raise ValueError("I12 unit missing from completed original report")
            folder = parent/scenario/f"seed{cfg['generation']['seed']}"
            case["units"][scenario] = _unit(folder, alias, scenario, case, records[(alias, scenario)])
        except (OSError, ValueError, KeyError, IndexError) as error:
            case["unit_errors"][scenario] = f"{type(error).__name__}: {error}"
    return case


def _baseline(case, baseline_dir, dataset_root, repo_root):
    if baseline_dir is None:
        return None, "NOT_PROVIDED: historical H11/H12 outputs unavailable; no numeric substitute"
    try:
        old = R.load_review_case(baseline_dir, dataset_root, case["alias"], repo_root=repo_root)
        if old["source_sha256"] != case["source_sha256"] or old["family"].sha256() != case["family"].sha256():
            raise ValueError("Historical source/family differs; comparison would change spatial inputs")
        return old, "AVAILABLE" if not old["unit_errors"] else "PARTIAL: "+json.dumps(old["unit_errors"], ensure_ascii=False)
    except (OSError, ValueError, KeyError, IndexError) as error:
        return None, f"UNAVAILABLE: {type(error).__name__}: {error}"


def _empty(alias, arm, scenario, view, reason):
    return {"case": alias, "arm": arm, "scenario": scenario, "view": view,
            "status": "NA", "na_reason": reason, "mae": None, "ssim": None,
            "ret_dice": None, "ret_fp_ml": None, "ret_fp_components": None,
            "segmentation_na_reason": _NO_MASK}


def _metrics(case, arm, scenario, view, image, validity):
    family, arrays = case["family"], case["arrays"]
    roi, usable, coverage = R._reference_roi(case)
    row = {"case": case["alias"], "arm": arm, "scenario": scenario, "view": view,
           "status": "MEASURED", **coverage, "ret_dice": None, "ret_fp_ml": None,
           "ret_fp_components": None, "segmentation_na_reason": _NO_MASK,
           "track": "TRAIN_real_POST_descriptive_reference" if scenario == "zero"
           else "counterfactual_POST_reference_ONLY_not_true_outcome_target"}
    valid = usable & validity & np.isfinite(image) & np.isfinite(arrays["post_image"])
    for name, function in (("mae", roi_mae), ("ssim", roi_ssim)):
        value, reason = ((None, coverage["input_na_reason"]) if coverage["input_na_reason"]
                         else function(image, arrays["post_image"], roi, valid))
        row[name], row[name+"_na_reason"] = value, reason
    outside = family.coverage & family.support & ~family.field
    row["outside_F_voxels"] = int(outside.sum())
    for name, function in (("mae", roi_mae), ("ssim", roi_ssim)):
        row["outside_F_"+name], row["outside_F_"+name+"_na_reason"] = function(
            image, family.source, outside, validity & np.isfinite(image))
    zero_weight = (family.weight == 0) & family.coverage
    if view == "composed":
        row["mechanical_preserve_max"] = float(np.max(np.abs(image-family.source)[zero_weight])) if zero_weight.any() else None
        row["mechanical_preserve_within1e-6"] = (row["mechanical_preserve_max"] <= 1e-6
                                                if row["mechanical_preserve_max"] is not None else None)
    return R._safe(row)


def _metric_rows(case, baseline, baseline_status):
    family, arrays = case["family"], case["arrays"]
    rows = [_metrics(case, "PRE_copy", "zero", "reference", arrays["pre_image"], family.coverage),
            _metrics(case, "filled_initializer", "zero", "reference", family.source, family.coverage)]
    for scenario in case["cfg"]["generation"]["scenario_ids"]:
        for arm in ("H11", "H12", "I12"):
            unit = (case["units"].get(scenario) if arm == "I12" else
                    baseline["units"].get(arm, {}).get(scenario) if baseline is not None else None)
            reason = case["unit_errors"].get(scenario, "missing I12 unit") if arm == "I12" else baseline_status
            for view in _VIEWS:
                rows.append(_empty(case["alias"], arm, scenario, view, reason) if unit is None else
                            _metrics(case, arm, scenario, view, unit["raw_image" if view == "raw" else "image"], unit["validity"]))
    indexed = {(row["arm"], row["scenario"], row["view"]): row for row in rows}
    for row in rows:
        if row["arm"] != "I12":
            continue
        for arm, label in (("PRE_copy", "PRE_copy"), ("filled_initializer", "fill"), ("H12", "H12")):
            other = indexed.get((arm, row["scenario"], row["view"])) if arm == "H12" else indexed[(arm, "zero", "reference")]
            for metric in ("mae", "ssim"):
                a, b = (other.get(metric) if other else None), row.get(metric)
                value = None if a is None or b is None else a-b if metric == "mae" else b-a
                row[metric+"_gain_over_"+label] = value
                row[metric+"_gain_over_"+label+"_na_reason"] = "missing_or_NA_comparator" if value is None else ""
    return rows


def _render(case, baseline, baseline_status, scenario, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    family, arrays = case["family"], case["arrays"]
    centre_float = np.argwhere(family.core).mean(0)
    centres = np.rint(centre_float).astype(int)
    world = _world(centres, family.frame_affine)
    rows = [("PRE thật — chưa fill", arrays["pre_image"]),
            ("POST thật — đã registration", arrays["post_image"]),
            ("Khởi tạo PRE đã fill — chưa sinh", family.source)]
    for view in _VIEWS:
        key = "raw_image" if view == "raw" else "image"
        label = "RAW, chưa ghép" if view == "raw" else "COMPOSED, ảnh cuối"
        if baseline is not None:
            for arm in ("H11", "H12"):
                unit = baseline["units"].get(arm, {}).get(scenario)
                rows.append((f"{arm} cũ — {label}", unit[key] if unit is not None else None))
        unit = case["units"].get(scenario)
        rows.append((f"I12 chỉ sinh MRI — {label}", unit[key] if unit is not None else None))
    aspects = (family.spacing[1]/family.spacing[2], family.spacing[0]/family.spacing[2], family.spacing[0]/family.spacing[1])
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 2.6*len(rows)), squeeze=False)
    try:
        cmap = plt.get_cmap("gray").with_extremes(bad="#526071")
        for index, (label, image) in enumerate(rows):
            for column, plane in enumerate(("Axial", "Coronal", "Sagittal")):
                ax = axes[index, column]
                ax.set_axis_off()
                ax.set_title(label+"\n"+plane, fontsize=9)
                if image is None:
                    ax.text(.5, .5, "NA — thiếu output đã lưu", ha="center", va="center", transform=ax.transAxes)
                else:
                    ax.imshow(np.ma.masked_invalid(_plane(image, column, centres)), origin="lower", cmap=cmap,
                              vmin=0, vmax=1, aspect=aspects[column], interpolation="nearest")
        description = "0 mm" if scenario == "zero" else case["cfg"]["generation"]["command_text"][case["alias"]]
        fig.suptitle(f"{case['alias']} | {scenario}: {description}\nCùng mặt cắt PRE ZYX {centres.tolist()} / "
                     f"RAS mm {[round(v,2) for v in world]}; cửa sổ chung [0,1]", fontsize=11)
        note = ("Hàng PRE/POST là ảnh thật. Fill là khởi tạo, không phải ảnh sinh. RAW và COMPOSED được tách rõ.\n"
                "I12 không sinh mask; không có Dice/FP. Khoảng raw xám xanh = ngoài vùng đã sinh.\n"
                "Hai ca TRAIN / một seed; chưa xác nhận chất lượng lâm sàng hoặc khả năng tổng quát.")
        if baseline is None:
            note += "\nH11/H12 cũ không có ở máy này; không thay bằng ảnh copy."
        fig.text(.5, .009, note, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .969))
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=110)
    finally:
        plt.close(fig)
    return {"path": str(path), "sha256": R._sha(path), "rows": [label for label, _ in rows],
            "slice_indices_zyx": centres.tolist(), "intersection_RAS_mm": world,
            "slice_selection": "rounded PRE-core centroid, independent of model/POST outputs",
            "window": [0, 1], "baseline_status": baseline_status,
            "orientation": "positive axis-aligned RAS; axial/coronal +R on screen-left; no implicit resampling"}


def _html(report, figures, paths):
    parts = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>I12 — so sánh MRI</title>',
             '<style>body{font:15px system-ui;max-width:1400px;margin:24px auto;padding:0 15px}img{width:100%;height:auto}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:5px}.note{background:#eef4fb;padding:15px}</style>',
             '<h1>I12: chỉ sinh MRI — đọc kết quả đã lưu</h1>',
             ('<p class="note">Đọc lần lượt PRE thật → POST thật → khởi tạo đã fill → RAW sinh → COMPOSED cuối. '
             'Mọi ảnh cùng mặt cắt và cửa sổ [0,1]. H11/H12 cũ chỉ xuất hiện khi có đúng output/hash/geometry. '
             'Không có mask I12: Dice và segmentation FP là NA, không phải 0.</p>'),
             ('<p>MAE thấp hơn, SSIM cao hơn là giống POST tham chiếu hơn trên ROI chung. Lệnh requested là '
             'kịch bản giả định, không bắt buộc tái hiện ca mổ thật. Hai ca TRAIN, một seed; không có CI hoặc kết luận lâm sàng.</p>'),
             ('<h2>Bảng chỉ số</h2><p>NA giữ nguyên lý do; gain dương là tốt hơn đối chứng cho chỉ số tương ứng. '
             'Raw/composed ngoài F được báo riêng theo cột view.</p>'), '<table><tr>']
    columns = ("case", "arm", "scenario", "view", "mae", "ssim", "mae_gain_over_H12", "outside_F_mae", "ret_dice", "na_reason")
    parts.append(''.join('<th>'+html.escape(column)+'</th>' for column in columns)+'</tr>')
    for row in report["metric_rows"]:
        cells = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, float):
                value = f"{value:.5f}"
            cells.append('<td>'+html.escape("NA" if value is None else str(value))+'</td>')
        parts.append('<tr>'+''.join(cells)+'</tr>')
    parts.append('</table>')
    for alias, status in report["cases"].items():
        parts.append('<h2>'+html.escape(alias)+'</h2><p>H11/H12: '+html.escape(status.get("baseline_status", "NA"))+'</p>')
        if status.get("reason"):
            parts.append('<p>'+html.escape(status["reason"])+'</p>')
        for figure in figures.get(alias, []):
            raw = Path(figure["path"]).read_bytes()
            parts.append('<img alt="'+html.escape(alias)+' MRI comparison" src="data:image/png;base64,'+
                         base64.b64encode(raw).decode('ascii')+'">')
    parts.append('<p>CSV: '+html.escape(Path(paths["csv"]).name)+'; JSON: '+html.escape(Path(paths["report"]).name)+'.</p></html>')
    return '\n'.join(parts)


def review_image_only_run(run_dir, dataset_root, *, repo_root=".", baseline_dir=None, say=print):
    """Write a new ``analysis`` folder with bound CPU metrics and embedded PNGs."""
    run, cfg, identity, original = _run(run_dir)
    output = run/"analysis"
    if output.exists():
        raise FileExistsError("I12 analysis exists; completed review records are never overwritten")
    output.mkdir()
    rows, cases, figures = [], {}, {}
    for alias in cfg["generation"]["patients"]:
        say(f"I12 CPU review {alias}: saved MRI only, no model execution")
        try:
            case = _case(run, cfg, identity, original, dataset_root, repo_root, alias)
            baseline, baseline_status = _baseline(case, baseline_dir, dataset_root, repo_root)
            case_rows = _metric_rows(case, baseline, baseline_status)
            cases[alias] = {"status": "LOADED", "source_npz_sha256": case["source_sha256"],
                            "family_sha256": case["family"].sha256(), "baseline_status": baseline_status,
                            "family_bindings": case["family_bindings"],
                            "unit_errors": case["unit_errors"],
                            "unit_bindings": {name: unit["bindings"] for name, unit in case["units"].items()}}
            folder = output/"figures"/alias
            folder.mkdir(parents=True)
            figures[alias] = [_render(case, baseline, baseline_status, scenario, folder/(scenario+"_comparison.png"))
                              for scenario in cfg["generation"]["scenario_ids"]]
            rows.extend(case_rows)
        except (OSError, ValueError, KeyError, IndexError) as error:
            reason = f"{type(error).__name__}: {error}"
            cases[alias] = {"status": "INVALID_SOURCE_OR_GEOMETRY", "reason": reason}
            rows.extend(_empty(alias, "I12", scenario, view, reason)
                        for scenario in cfg["generation"]["scenario_ids"] for view in _VIEWS)
    report = R._safe({"version": "text3d-image-only-review-v1", "status": "COMPLETE" if all(
        case["status"] == "LOADED" and not case["unit_errors"] for case in cases.values()) else "COMPLETE_WITH_NA_INPUTS",
        "identity_sha256": identity["identity_sha256"], "original_report_sha256": R._sha(run/"report.json"),
        "cases": cases, "metric_rows": rows, "figures": figures,
        "metric_conventions": {"ROI": "historical common PRE-core interior, >=500voxels and <=5% missing",
                               "MAE": "normalized intensity [0,1]; lower better", "SSIM": "axial7x7 historical roi_ssim; higher better",
                               "Dice_FP": "NA: image-only arm does not produce segmentation", "outside_F": "RAW and COMPOSED separate; composed preservation mechanical"},
        "scope": "TWO_TRAIN_CASES_ONE_SEED_DESCRIPTIVE_NO_CI_OR_CLINICAL_PROMOTION",
        "baseline_dir": str(baseline_dir) if baseline_dir is not None else None})
    paths = {"root": str(output), "csv": str(output/"metrics.csv"), "report": str(output/"report.json"),
             "html": str(output/"gallery_standalone.html")}
    _write(output/"report.json", report)
    columns = sorted({key for row in report["metric_rows"] for key in row})
    with (output/"metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(report["metric_rows"])
    with (output/"gallery_standalone.html").open("x", encoding="utf-8") as stream:
        stream.write(_html(report, figures, paths))
    _write(output/"files_sha256.json", {str(path.relative_to(output)): R._sha(path)
                                      for path in sorted(output.rglob('*')) if path.is_file()})
    return paths


def show_image_only_results(summary_or_run_dir):
    """Display embedded comparison HTML and the complete CSV without model imports."""
    value = summary_or_run_dir
    if isinstance(value, dict):
        value = value.get("review", value.get("analysis", value))
        if not isinstance(value, dict) or "html" not in value:
            raise ValueError("Expected review paths returned by review_image_only_run")
        paths = value
    else:
        root = Path(value).resolve()
        root = root if (root/"gallery_standalone.html").exists() else root/"analysis"
        paths = {"root": str(root), "html": str(root/"gallery_standalone.html"),
                 "csv": str(root/"metrics.csv"), "report": str(root/"report.json")}
    from IPython.display import HTML, display

    display(HTML(Path(paths["html"]).read_text(encoding="utf-8")))
    with Path(paths["csv"]).open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.reader(stream))
    table = '<h3>CSV đầy đủ</h3><div style="overflow:auto"><table border="1">'+''.join(
        '<tr>'+''.join('<td>'+html.escape(value if value else 'NA')+'</td>' for value in row)+'</tr>'
        for row in csv_rows)+'</table></div>'
    display(HTML(table))
    return paths
