"""CPU-only, matched OFF/ON review of generation-only I12 z-TV outputs.

Uses the EXP-012/013 half-second-difference formula without importing its
torch-dependent orchestration module. No fitting, inference, mask generation,
strength selection, confidence interval or clinical promotion occurs here.
"""
import base64
import csv
import hashlib
import html
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import text3d_image_only_review as I
from . import text3d_review as R
from .manifest import canonical_json
from .representation import crop_forward
from .text3d_review_figures import _array_hash, _plane, _world

_VARIANTS = ("off", "on")
_VIEWS = ("raw", "composed")
_CROSS = ndimage.generate_binary_structure(3, 1)
_MEASURES = ("mae", "ssim", "roughness_z_f", "detail_yx_f", "roughness_z_p95_f", "outside_F_mae")


def _run(run_dir):
    run = Path(run_dir).resolve()
    cfg, tv_cfg, identity, report = (R._read(run/name) for name in
                                    ("config.json", "tv_config.json", "identity.json", "report.json"))
    plain = {key: value for key, value in identity.items() if key != "identity_sha256"}
    if (identity.get("version") != "text3d-image-only-tv-v1" or tv_cfg.get("version") != identity["version"]
            or cfg.get("version") != "text3d-image-only-v1" or identity.get("config") != cfg
            or identity.get("tv_config") != tv_cfg or R._json_hash(plain) != identity.get("identity_sha256")
            or report.get("identity_sha256") != identity["identity_sha256"]
            or report.get("checkpoint_sha256") != identity["parent"]["checkpoint_sha256"]
            or report.get("tv_config_sha256") != R._json_hash(tv_cfg)
            or tv_cfg.get("variants") != list(_VARIANTS) or report.get("training_updates") != 0):
        raise ValueError("TV run config/identity/report/no-training binding differs")
    return run, cfg, tv_cfg, identity, report


def _calibration(run, tv_cfg, identity, report):
    provenance = R._read(run/"calibration/sources.json")
    scale = R._read(run/"calibration/scale.json")
    body = {key: value for key, value in scale.items() if key != "sha256"}
    expected_sha = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    if (provenance != report.get("calibration") or provenance.get("source") != "24_FROZEN_TRAIN_PRE_ONLY"
            or provenance.get("post_keys_read") is not False or provenance.get("training_updates") != 0
            or provenance.get("source_exports") != {key: {"npz_sha256": value["npz_sha256"]}
                                                    for key, value in identity["source_exports"].items()}
            or len(identity["source_exports"]) != 24 or scale.get("patients") != 24
            or scale.get("settings") != tv_cfg["tv"]["scale"]
            or scale.get("sha256") != expected_sha or provenance.get("scale_sha256") != expected_sha
            or provenance.get("scale_file_sha256") != R._sha(run/"calibration/scale.json")):
        raise ValueError("TV scale/source/calibration binding differs")
    sigma = np.asarray(scale["sigma"], float)
    if sigma.shape != (4,) or not np.isfinite(sigma).all() or (sigma < tv_cfg["tv"]["scale"]["floor"]).any():
        raise ValueError("TV calibrated sigma must be four finite values above its floor")
    return scale


def _definition(run, row, case, tv_cfg):
    alias, scenario, family = row["case"], row["scenario"], case["family"]
    relative = Path(row["tv_definition"]["file"])
    expected = Path("generation/I12")/alias/scenario/"tv_support/tvdefinition.json"
    path = run/relative
    if relative != expected or R._sha(path) != row["tv_definition"]["sha256"]:
        raise ValueError("TV definition path/hash differs")
    saved = R._read(path)
    files = saved.pop("files", None)
    if (saved != row.get("tv") or saved.get("source") != "PRE_ONLY_SCENARIO_R_VALID"
            or saved.get("scenario") != scenario or saved.get("family_sha256") != family.sha256()
            or saved.get("delta_RAS_mm") != family.records[scenario]["delta_RAS_mm"]
            or saved.get("frame_shape_zyx") != list(family.core.shape)
            or not np.array_equal(saved["frame_affine_xyz_to_ras"], family.frame_affine)
            or saved.get("slice_indices") != list(range(family.start, family.start+family.slices))
            or not saved.get("all_pixels_rule") or saved.get("post_derived_protection") is not False
            or not isinstance(files, dict) or set(files) != {"tv_support.npz"}):
        raise ValueError("TV definition PRE-family/support contract differs")
    for name in ("lam", "solver", "h0_mm", "dz_mm", "erode_mm", "cell"):
        if saved.get(name) != tv_cfg["tv"][name]:
            raise ValueError("TV definition/config differs: "+name)
    sigma = np.asarray(saved["sigma"], float)
    if (sigma.shape != (4,) or not np.isfinite(sigma).all() or (sigma <= 0).any()
            or not np.array_equal(sigma, case["scale"]["sigma"])):
        raise ValueError("TV channel scales must be four finite positive values")
    support_path = path.parent/"tv_support.npz"
    if R._sha(support_path) != files["tv_support.npz"]:
        raise ValueError("TV support NPZ hash differs")
    with np.load(support_path, allow_pickle=False) as archive:
        if set(archive.files) != {"region", "cells", "edges"}:
            raise ValueError("TV support keys differ")
        region, cells, edges = (archive[name].copy() for name in ("region", "cells", "edges"))
    expected_region = ndimage.distance_transform_edt(family.conditions[scenario].R_valid,
                                                    sampling=family.spacing) > saved["erode_mm"]
    expected_region &= family.support & family.coverage & (family.weight == 1.)
    grid = crop_forward(expected_region[family.zs].astype(np.uint8), family.crop).astype(bool)
    cell = saved["cell"]
    expected_cells = grid.reshape(len(grid), grid.shape[1]//cell, cell, grid.shape[2]//cell, cell).all(axis=(2, 4))
    expected_edges = expected_cells[:-1] & expected_cells[1:]
    for name, value, expected_value in (("region", region, expected_region), ("cells", cells, expected_cells),
                                         ("edges", edges, expected_edges)):
        if (value.dtype.kind != "b" or not np.array_equal(value, expected_value)
                or _array_hash(value) != saved[name+"_sha256"]):
            raise ValueError("TV saved PRE support differs: "+name)
    if (saved["region_voxels"] != int(region.sum()) or saved["cells"] != int(cells.sum())
            or saved["edges"] != int(edges.sum())
            or saved["status"] != ("READY" if edges.any() else "NO_TV_EDGES")):
        raise ValueError("TV support counts/status differ")
    return dict(saved, definition_sha256=row["tv_definition"]["sha256"], support_file_sha256=files["tv_support.npz"])


def _sampling(row, definition, cfg):
    sampling = row["saved"]["sampling"]
    steps = sampling.get("actual_denoising_steps")
    schedule = sampling.get("timesteps")
    if (sampling.get("configured_inference_steps") != cfg["generation"]["num_inference_steps"]
            or sampling.get("start_timestep") != cfg["generation"]["t_start"]
            or not isinstance(schedule, list) or not schedule or steps != len(schedule)
            or schedule[0] != cfg["generation"]["t_start"]
            or any(a <= b for a, b in pairwise(schedule))):
        raise ValueError("TV saved sampling suffix metadata differs")
    if row["variant"] == "off":
        if sampling.get("z_tv") is not False or sampling.get("tv") is not None or row.get("tv_status") != "OFF":
            raise ValueError("OFF output unexpectedly reports TV")
        return
    record = sampling.get("tv", {})
    expected_status = "SOLVED" if definition["edges"] else "NO_TV_EDGES"
    expected_inner_status = "SOLVED" if definition["edges"] else "NO_ELIGIBLE_TV_EDGES"
    if (sampling.get("z_tv") is not True or record.get("status") != expected_status
            or row.get("tv_status") != expected_status
            or record.get("position") != "full_Z_after_CFG_before_DDIM" or record.get("mask_rows") != 0):
        raise ValueError("ON output lacks verified TV execution/status")
    for name in ("lam", "solver", "h0_mm", "dz_mm", "cells", "edges", "cells_sha256", "edges_sha256"):
        if record.get(name) != definition[name]:
            raise ValueError("ON TV execution/definition differs: "+name)
    if not np.array_equal(np.asarray(record.get("sigma"), np.float32), np.asarray(definition["sigma"], np.float32)):
        raise ValueError("ON TV sigma differs from calibrated float32 scales")
    summary, logs = record.get("summary", {}), record.get("steps", [])
    if (summary.get("steps") != steps or summary.get("failed_steps") != 0 or len(logs) != steps
            or [step.get("t") for step in logs] != schedule
            or summary.get("no_edge_steps") != (steps if not definition["edges"] else 0)):
        raise ValueError("ON TV step logs/summary differ or contain failure")
    channel_records = []
    for step in logs:
        channels = step.get("channels", [])
        if step.get("status") != expected_inner_status or len(channels) != 4:
            raise ValueError("ON TV step/channel status differs")
        for channel in channels:
            channel_records.append(channel)
            gap, iterations = channel.get("relative_gap"), channel.get("iterations")
            if (channel.get("status") != expected_inner_status or gap is None or not np.isfinite(gap)
                    or gap > definition["solver"]["tolerance"] or gap < -1e-6
                    or not isinstance(iterations, int) or iterations < 0
                    or iterations > definition["solver"]["max_iterations"]):
                raise ValueError("ON TV channel failed convergence evidence")
    if (summary.get("max_iterations") != max(channel["iterations"] for channel in channel_records)
            or not np.isclose(summary.get("max_relative_gap", np.nan),
                              max(channel["relative_gap"] for channel in channel_records), rtol=0, atol=1e-10)):
        raise ValueError("ON TV summary maxima differ from saved channel logs")
    for name in ("cells", "edges", "lam", "solver"):
        if summary.get(name) != definition[name]:
            raise ValueError("ON TV summary/definition differs: "+name)


def _case(run, cfg, tv_cfg, identity, original, dataset_root, repo_root, alias):
    cpu_cfg = R.load_cpu_config(repo_root=repo_root)
    source = R.training_sources(dataset_root, cpu_cfg)[alias]
    actual = R._sha(source)
    if (identity["source_exports"][alias]["npz_sha256"] != actual
            or R._read(source.with_suffix(".json"))["npz_sha256"] != actual):
        raise ValueError("TV TRAIN source differs from identity/sidecar")
    names = (*R.PRE_KEYS, "post_image", "post_foreground", "post_support")
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in names}
    shape, affine = arrays["pre_image"].shape, arrays["frame_affine"]
    if (any(arrays[key].shape != shape for key in names if key != "frame_affine")
            or not np.isfinite(arrays["pre_image"]).all() or not np.isfinite(arrays["post_image"]).all()
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[:3, :3], np.eye(3), atol=1e-6)):
        raise ValueError("TV review requires the shared axis-aligned 1 mm RAS frame")
    flag = cfg["generation"]["patients"][alias]["ret_flag"]
    family, commands = R._family(arrays, cfg, flag, cfg["generation"]["command_text"][alias])
    parent = run/"generation/I12"/alias
    binding = I._family_checks(parent, family, cfg["generation"]["scenario_ids"])
    case = {"alias": alias, "cfg": cfg, "arrays": arrays, "family": family, "commands": commands,
            "source_sha256": actual, "family_bindings": binding, "units": {}, "records": {},
            "unit_errors": {}, "definitions": {}, "scale": _calibration(run, tv_cfg, identity, original)}
    records = {}
    for row in original.get("generation", []):
        if row.get("arm") != "I12" or row.get("case") != alias:
            continue
        key = (row["scenario"], row["variant"])
        if key in records:
            raise ValueError("Duplicate TV generation row")
        records[key] = row
    for scenario in cfg["generation"]["scenario_ids"]:
        case["units"][scenario], case["records"][scenario] = {}, {}
        for variant in _VARIANTS:
            label = scenario+"/"+variant
            try:
                row = records[(scenario, variant)]
                case["records"][scenario][variant] = row
                if row["status"] != "COMPLETE":
                    raise ValueError("Saved output "+row["status"]+": "+row.get("error", "not technically complete"))
                definition = _definition(run, row, case, tv_cfg)
                if scenario in case["definitions"] and case["definitions"][scenario] != definition:
                    raise ValueError("OFF/ON TV definitions differ")
                case["definitions"][scenario] = definition
                _sampling(row, definition, cfg)
                folder = parent/scenario/variant/f"seed{cfg['generation']['seed']}"
                case["units"][scenario][variant] = I._unit(folder, alias, scenario, case, row)
            except (OSError, ValueError, KeyError, IndexError) as error:
                case["unit_errors"][label] = f"{type(error).__name__}: {error}"
    return case


def _roughness(case, image):
    """EXP-012/013 formula: median |f_s-(f_previous+f_next)/2|, 1 mm."""
    roi, _, coverage = R._reference_roi(case)
    n = int(roi.sum())
    empty = {"roughness_voxels": n, "roughness_z_f": None, "detail_yx_f": None,
             "roughness_z_p95_f": None, "roughness_z_to_yx": None, "roughness_na_reason": ""}
    if coverage["input_na_reason"]:
        return dict(empty, roughness_na_reason=coverage["input_na_reason"])
    mu, brain = case["family"].levels
    if not np.isfinite([mu, brain]).all() or brain <= mu:
        return dict(empty, roughness_na_reason="invalid_PRE_fixed_f_levels")
    needed = ndimage.binary_dilation(roi, structure=_CROSS)
    if not np.isfinite(image[needed]).all():
        return dict(empty, roughness_na_reason="nonfinite_at_or_next_to_common_ROI")
    f = (np.asarray(image, np.float64)-mu)/(brain-mu)
    parts = [np.abs(f-.5*(np.roll(f, 1, axis)+np.roll(f, -1, axis)))[roi] for axis in range(3)]
    z, yx = parts[0], np.concatenate(parts[1:])
    mz, myx = float(np.median(z)), float(np.median(yx))
    return dict(empty, roughness_z_f=mz, detail_yx_f=myx, roughness_z_p95_f=float(np.percentile(z, 95)),
                roughness_z_to_yx=mz/myx if myx >= .001 and myx > 0 else None,
                roughness_ratio_na_reason="" if myx >= .001 and myx > 0 else "inplane_below_inherited_0.001f_floor")


def _control(case, scenario, identity):
    records, units = case["records"][scenario], case["units"][scenario]
    if not all(name in records and name in units for name in _VARIANTS):
        return {"matched_inputs": False, "comparison_eligible": False, "na_reason": "MISSING_OR_FAILED_OUTPUT"}
    off, on = (records[name] for name in _VARIANTS)
    required = {"shared_sha256", "sdf_sha256", "prompt", "noise_sha256", "slices"}
    checks = {"same_inputs": required.issubset(off.get("inputs", {})) and off["inputs"] == on.get("inputs"),
              "same_checkpoint": off.get("checkpoint_sha256") == on.get("checkpoint_sha256") == identity["parent"]["checkpoint_sha256"],
              "same_batch": off.get("batch") == on.get("batch") and off.get("batch") is not None,
              "same_seed": off.get("seed") == on.get("seed") == case["cfg"]["generation"]["seed"],
              "same_source": off["source_npz_sha256"] == on["source_npz_sha256"],
              "same_family": off["family_sha256"] == on["family_sha256"]}
    checks["same_sampling_schedule"] = off["saved"]["sampling"]["timesteps"] == on["saved"]["sampling"]["timesteps"]
    matched = all(checks.values())
    edges = case["definitions"][scenario]["edges"]
    eligible = matched and edges > 0 and on.get("tv_comparison_eligible") is True and on.get("tv_status") == "SOLVED"
    reason = "INPUT_OR_CHECKPOINT_OR_BATCH_MISMATCH" if not matched else "NO_TV_EDGES" if not edges else (
        "ON_TV_NOT_ELIGIBLE" if not eligible else "")
    return dict(checks, matched_inputs=matched, comparison_eligible=eligible, na_reason=reason)


def _rows(case, identity):
    rows, pairs = [], []
    for scenario in case["cfg"]["generation"]["scenario_ids"]:
        control = _control(case, scenario, identity)
        definition = case["definitions"].get(scenario, {})
        for view in _VIEWS:
            by_variant = {}
            for variant in _VARIANTS:
                unit = case["units"][scenario].get(variant)
                if unit is None:
                    row = I._empty(case["alias"], "I12", scenario, view,
                                   case["unit_errors"].get(scenario+"/"+variant, "missing output"))
                else:
                    image = unit["raw_image" if view == "raw" else "image"]
                    row = I._metrics(case, "I12", scenario, view, image, unit["validity"])
                    row.update(_roughness(case, image))
                row.update(variant=variant, tv_region_voxels=definition.get("region_voxels"),
                           tv_latent_cells=definition.get("cells"), tv_z_edges=definition.get("edges"),
                           tv_comparison_eligible=control["comparison_eligible"])
                rows.append(row); by_variant[variant] = row
            pair = {"case": case["alias"], "scenario": scenario, "view": view, **control,
                    "roi_voxels": by_variant["off"].get("roi_voxels"), "tv_latent_cells": definition.get("cells"),
                    "tv_z_edges": definition.get("edges"), "direction": "ON minus OFF; descriptive, no automatic quality decision"}
            for metric in _MEASURES:
                a, b = (by_variant[name].get(metric) for name in _VARIANTS)
                valid = control["comparison_eligible"] and a is not None and b is not None
                pair[metric+"_on_minus_off"] = b-a if valid else None
                pair[metric+"_difference_na_reason"] = "" if valid else control["na_reason"] or "METRIC_NA"
            pairs.append(pair)
    return rows, pairs


def _render(case, scenario, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    family, arrays = case["family"], case["arrays"]
    centres = np.rint(np.argwhere(family.core).mean(0)).astype(int)
    world = _world(centres, family.frame_affine)
    fig, axes = plt.subplots(5, 6, figsize=(20, 13.5), squeeze=False)
    roles = ("PRE thật — chưa fill", "POST thật — đã registration", "Khởi tạo fill — chưa sinh",
             "I12 RAW — chưa ghép", "I12 COMPOSED — ảnh cuối")
    references = (arrays["pre_image"], arrays["post_image"], family.source)
    aspect = (family.spacing[1]/family.spacing[2], family.spacing[0]/family.spacing[2], family.spacing[0]/family.spacing[1])
    try:
        cmap = plt.get_cmap("gray").with_extremes(bad="#526071")
        for group, variant in enumerate(_VARIANTS):
            unit = case["units"][scenario].get(variant)
            volumes = [*references, unit["raw_image"] if unit else None, unit["image"] if unit else None]
            for row, (role, volume) in enumerate(zip(roles, volumes)):
                for plane, name in enumerate(("Axial", "Coronal", "Sagittal")):
                    ax = axes[row, group*3+plane]; ax.set_axis_off()
                    ax.set_title(f"TV {variant.upper()} | {role}\n{name}", fontsize=8.5)
                    if volume is None:
                        ax.text(.5, .5, "NA — thiếu/lỗi output\nKhông thay bằng ảnh OFF", ha="center", va="center", transform=ax.transAxes)
                    else:
                        ax.imshow(np.ma.masked_invalid(_plane(volume, plane, centres)), cmap=cmap, vmin=0, vmax=1,
                                  origin="lower", aspect=aspect[plane], interpolation="nearest")
        counts = case["definitions"].get(scenario, {})
        fig.suptitle(f"{case['alias']} | {scenario} | OFF bên trái / ON bên phải | cùng checkpoint, lệnh và seed11\n"
                     f"PRE-selected ZYX {centres.tolist()}, RAS mm {[round(v,2) for v in world]}; cửa sổ [0,1]; "
                     f"TV cells/edges={counts.get('cells','NA')}/{counts.get('edges','NA')}", fontsize=12)
        fig.text(.5, .008, "PRE/POST/fill được lặp hai bên để đối chiếu đúng mặt cắt. RAW và COMPOSED tách riêng; raw ngoài vùng sinh có màu xám xanh.\n"
                 "TV có thể làm mất chi tiết/cấu trúc sáng; giảm roughness chưa đủ để gọi ảnh tốt hơn. I12 không sinh mask: Dice/FP là NA. Hai ca TRAIN, một seed; không có CI/clinical promotion.",
                 ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, .045, 1, .947))
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=110)
    finally:
        plt.close(fig)
    return {"path": str(path), "sha256": R._sha(path), "slice_indices_zyx": centres.tolist(),
            "intersection_RAS_mm": world, "window": [0, 1], "layout": "OFF left3columns, ON right3columns",
            "slice_selection": "rounded PRE-core centroid, never selected from outcomes"}


def _csv(path, rows):
    columns = sorted({key for row in rows for key in row})
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)


def _html(report):
    parts = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>I12 TV OFF / ON</title>',
             '<style>body{font:15px system-ui;max-width:1800px;margin:24px auto;padding:0 15px}img{width:100%;height:auto}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:5px}</style>',
             '<h1>I12: so sánh z-TV OFF và ON, không train lại</h1>',
             ('<p>OFF/ON được sinh lại từ cùng checkpoint, input và seed. Bảng hiệu số chỉ có giá trị khi ghép cặp hợp lệ. '
             'Không có TV edges, lỗi solver/output hoặc lệch input → hiệu số NA, không gọi là cải thiện. '
             'MAE thấp hơn/SSIM cao hơn chỉ là giống POST tham chiếu hơn; requested là kịch bản giả định.</p>'),
             ('<p>Roughness z và detail yx dùng median |f − (hai láng giềng)/2| theo EXP012/013, cùng ROI và mức f cố định từ PRE; '
             'lưới 1 mm. Giảm cả detail có thể là làm mờ. Dice/FP luôn NA vì I12 không có mask. Hai ca TRAIN/một seed, không CI.</p>'),
             '<h2>Hiệu số ON − OFF</h2><table><tr>']
    columns = ("case", "scenario", "view", "comparison_eligible", "tv_latent_cells", "tv_z_edges",
               "mae_on_minus_off", "ssim_on_minus_off", "roughness_z_f_on_minus_off", "detail_yx_f_on_minus_off", "na_reason")
    parts.append(''.join('<th>'+html.escape(name)+'</th>' for name in columns)+'</tr>')
    for row in report["paired_rows"]:
        values = []
        for key in columns:
            value = row.get(key)
            values.append('<td>'+html.escape('NA' if value is None else f'{value:.5g}' if isinstance(value, float) else str(value))+'</td>')
        parts.append('<tr>'+''.join(values)+'</tr>')
    parts.append('</table>')
    for alias, case in report["cases"].items():
        parts.append('<h2>'+html.escape(alias)+'</h2>')
        if case.get("reason"):
            parts.append('<p>'+html.escape(case["reason"])+'</p>')
        for figure in case.get("figures", []):
            raw = Path(figure["path"]).read_bytes()
            parts.append('<img alt="Matched TV OFF ON" src="data:image/png;base64,'+base64.b64encode(raw).decode('ascii')+'">')
    parts.append('</html>')
    return '\n'.join(parts)


def review_image_only_tv(run_dir, dataset_root, *, repo_root=".", say=print):
    """Return paths to immutable CPU tables and embedded OFF/ON figures."""
    run, cfg, tv_cfg, identity, original = _run(run_dir)
    output = run/"analysis_tv"
    if output.exists():
        raise FileExistsError("TV review exists; completed evidence is never overwritten")
    output.mkdir()
    rows, pairs, cases = [], [], {}
    for alias in cfg["generation"]["patients"]:
        say(f"TV CPU review {alias}: no model or training execution")
        try:
            case = _case(run, cfg, tv_cfg, identity, original, dataset_root, repo_root, alias)
            case_rows, case_pairs = _rows(case, identity)
            folder = output/"figures"/alias; folder.mkdir(parents=True)
            figures = [_render(case, scenario, folder/(scenario+"_off_on.png")) for scenario in cfg["generation"]["scenario_ids"]]
            cases[alias] = {"status": "LOADED", "family_bindings": case["family_bindings"],
                            "source_npz_sha256": case["source_sha256"], "family_sha256": case["family"].sha256(),
                            "PRE_f_levels": list(case["family"].levels), "unit_errors": case["unit_errors"],
                            "definitions": case["definitions"], "figures": figures}
            rows.extend(case_rows); pairs.extend(case_pairs)
        except (OSError, ValueError, KeyError, IndexError, FloatingPointError) as error:
            reason = f"{type(error).__name__}: {error}"
            cases[alias] = {"status": "INVALID_CASE", "reason": reason}
            for scenario in cfg["generation"]["scenario_ids"]:
                for view in _VIEWS:
                    pair = {"case": alias, "scenario": scenario, "view": view, "comparison_eligible": False,
                            "matched_inputs": False, "na_reason": reason}
                    pair.update({name+"_on_minus_off": None for name in _MEASURES}); pairs.append(pair)
                    for variant in _VARIANTS:
                        rows.append(dict(I._empty(alias, "I12", scenario, view, reason), variant=variant))
    report = R._safe({"version": "text3d-image-only-tv-review-v1", "scope": "TWO_TRAIN_ONE_SEED_DESCRIPTIVE_NO_PROMOTION",
                     "identity_sha256": identity["identity_sha256"], "original_report_sha256": R._sha(run/"report.json"),
                     "training_updates": 0, "cases": cases, "metric_rows": rows, "paired_rows": pairs,
                     "eligible_metric_pairs": sum(pair["comparison_eligible"] for pair in pairs),
                     "status": "COMPLETE" if all(pair["comparison_eligible"] for pair in pairs) else "COMPLETE_WITH_NA_COMPARISONS",
                     "roughness_definition": {"formula": "median(abs(f - 0.5*(previous+next)))", "z": "axis0",
                                              "yx": "axes1and2 pooled", "units": "PRE-fixed f units at1mm half-second-difference",
                                              "ROI": "same historical common-core interior as MAE/SSIM; >=500 and<=5%missing",
                                              "ratio_yx_floor_f": .001, "source": "EXP012/013 formula, CPU-only implementation"},
                     "limitations": ["Lower z roughness alone is not better anatomy or cavity realism.",
                                     "TV may erase bright structure/rET; inspect raw detail and composed images.",
                                     "Image-only output has no segmentation; Dice/FP are NA.",
                                     "Requested-to-real-POST metrics are descriptive counterfactual references, not outcome truth."]})
    paths = {"root": str(output), "report": str(output/"report.json"), "csv": str(output/"metrics.csv"),
             "pairs_csv": str(output/"paired_differences.csv"), "html": str(output/"gallery_standalone.html")}
    I._write(output/"report.json", report); _csv(output/"metrics.csv", report["metric_rows"])
    _csv(output/"paired_differences.csv", report["paired_rows"])
    with (output/"gallery_standalone.html").open("x", encoding="utf-8") as stream:
        stream.write(_html(report))
    I._write(output/"files_sha256.json", {str(path.relative_to(output)): R._sha(path)
                                         for path in sorted(output.rglob('*')) if path.is_file()})
    return paths


def show_image_only_tv(summary_or_path):
    """Show the embedded gallery, complete per-output CSV and paired CSV."""
    if isinstance(summary_or_path, dict):
        paths = summary_or_path.get("tv_review", summary_or_path)
    else:
        root = Path(summary_or_path).resolve()
        root = root if (root/"gallery_standalone.html").exists() else root/"analysis_tv"
        paths = {"root": str(root), "report": str(root/"report.json"), "csv": str(root/"metrics.csv"),
                 "pairs_csv": str(root/"paired_differences.csv"), "html": str(root/"gallery_standalone.html")}
    I.show_image_only_results(paths)
    from IPython.display import HTML, display

    with Path(paths["pairs_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    table = '<h3>CSV hiệu số ON − OFF đầy đủ</h3><div style="overflow:auto"><table border="1">'+''.join(
        '<tr>'+''.join('<td>'+html.escape(value if value else 'NA')+'</td>' for value in row)+'</tr>' for row in rows)+'</table></div>'
    display(HTML(table))
    return paths
