"""CPU-only posthoc readouts of already completed TEXT3D main runs.

No model libraries, weights, fitting, inference, changed masks or clinical
success thresholds. Real POST comparisons are descriptive TRAIN references;
the requested counterfactual has no paired outcome ground truth.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .evaluation import roi_mae, roi_ssim
from .text3d_geometry import PRE_KEYS, build_family
from .text3d_probe import load_config as load_cpu_config
from .text3d_probe import training_sources
from .text3d_scenarios import compile_scenario, standard_scenarios
from .working_grid import image_back

_FACE = ndimage.generate_binary_structure(3, 1)
_FULL = np.ones((3, 3, 3), bool)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _run(run_dir):
    run = Path(run_dir).resolve()
    cfg, identity, report = (_read(run/name) for name in ("config.json", "identity.json", "report.json"))
    raw_identity = {k: v for k, v in identity.items() if k != "identity_sha256"}
    if (identity.get("config") != cfg or _json_hash(raw_identity) != identity.get("identity_sha256")
            or report.get("identity_sha256") != identity.get("identity_sha256")):
        raise ValueError("Run config/identity/report binding differs")
    if identity.get("version") != "text3d-main-gpu-v1" or cfg["generation"]["scenario_ids"] != ["zero", "requested"]:
        raise ValueError("Unsupported completed TEXT3D run")
    return run, cfg, identity, report


def _family(arrays, cfg, flag, command_text):
    g = cfg["generation"]
    commands = standard_scenarios(g["initial_family_magnitudes_mm"], ret_flag=flag, image_noise_seed=g["seed"])
    commands["requested"] = compile_scenario(command_text, image_noise_seed=g["seed"])
    if commands["requested"]["ret_flag"] != flag:
        raise ValueError("Saved command and presence flag disagree")
    geometry = cfg["geometry"]
    settings = {"geometry": geometry, "representation": {k: geometry[k] for k in ("crop_mm", "out_px", "cell")},
                "source": cfg["source"]}
    return build_family({k: arrays[k] for k in PRE_KEYS}, commands, cfg=settings), commands


def _nifti_checks(folder, meta, geometry, full, raw_grid, raw_labels):
    """Check available saved NIfTI against bound arrays, without implicit resampling."""
    results = {}
    expected = {"mri.nii.gz": full["image"], "labels.nii.gz": full["labels"],
                "validity.nii.gz": full["validity"]}
    hashes = dict(meta.get("saved", {}).get("export", {}).get("files", {}))
    hashes.update(meta.get("saved", {}).get("raw_export", {}))
    for name, bound in hashes.items():
        path = folder/"nifti"/name
        if not path.exists():
            continue
        if _sha(path) != bound:
            raise ValueError(f"{name}: saved NIfTI hash differs")
        image = nib.load(str(path))
        array = np.asanyarray(image.dataobj).transpose(2, 1, 0)
        raw = name.startswith("raw_")
        affine = geometry["raw_grid_affine_xyz_to_ras"] if raw else geometry["frame_affine_xyz_to_ras"]
        if (not np.allclose(image.affine, affine, rtol=0, atol=1e-5)
                or image.header.get_xyzt_units()[0] != "mm"):
            raise ValueError(f"{name}: saved NIfTI geometry/units differ")
        if name in expected and not np.array_equal(array, expected[name]):
            raise ValueError(f"{name}: NIfTI voxels differ from authoritative composed arrays")
        if name == "raw_labels.nii.gz" and not np.array_equal(array, raw_labels):
            raise ValueError("Raw labels differ between saved NIfTI and NPZ")
        if name == "raw_mri.nii.gz" and not np.allclose(array, raw_grid, rtol=0, atol=.5/65535+1e-7, equal_nan=True):
            raise ValueError("Raw NIfTI/NPZ difference exceeds the recorded uint16 quantization")
        results[name] = bound
    return results


def _unit(folder, family, command, source_hash, expected_meta=None):
    meta, geometry = _read(folder/"generation.json"), _read(folder/"geometry.json")
    if expected_meta is not None and meta != expected_meta:
        raise ValueError("Unit generation record differs from the completed run report")
    if (meta.get("status") != "COMPLETE" or meta.get("source_npz_sha256") != source_hash
            or meta.get("arm") != folder.parent.parent.name or meta.get("case") != folder.parent.name
            or meta.get("scenario") != folder.name
            or meta.get("family_sha256") != family.sha256() or meta.get("command") != command
            or geometry["envelope_sha256"] != family.sha256()):
        raise ValueError("Generation command/source/family binding differs")
    if (geometry["array_axes"] != "ZYX" or geometry["slab_start"] != family.start
            or geometry["slab_count"] != family.slices
            or geometry["frame_shape_zyx"] != list(family.core.shape)
            or not np.array_equal(geometry["frame_affine_xyz_to_ras"], family.frame_affine)):
        raise ValueError("Saved unit frame/slab differs from its PRE family")
    mapping = np.diag([family.crop["pixel_mm"], family.crop["pixel_mm"], 1., 1.])
    mapping[:3, 3] = [family.crop["axes"][1]["start"]+.5*family.crop["pixel_mm"]-.5,
                      family.crop["axes"][0]["start"]+.5*family.crop["pixel_mm"]-.5, family.start]
    if not np.allclose(geometry["raw_grid_affine_xyz_to_ras"], family.frame_affine@mapping, rtol=0, atol=1e-8):
        raise ValueError("Saved raw-grid affine differs from its declared crop/slab")
    for name, bound in geometry["files"].items():
        if _sha(folder/name) != bound:
            raise ValueError(f"{name}: authoritative unit hash differs")
    with np.load(folder/"context.npz", allow_pickle=False) as data:
        source = np.asarray(data["source"], np.float32)
    if not np.array_equal(source, family.source):
        raise ValueError("Saved source differs from the reconstructed PRE initialization")
    shape = family.core.shape
    with np.load(folder/"composed.npz", allow_pickle=False) as data:
        slab, labels, valid = (np.array(data[key]) for key in ("image", "labels", "validity"))
    expected = (family.slices, *shape[1:])
    if (slab.shape != expected or labels.shape != expected or valid.shape != expected
            or not np.isin(labels, (0, 1, 2, 3)).all() or not np.isin(valid, (0, 1)).all()
            or not np.array_equal(valid.astype(bool), family.coverage[family.zs])
            or (labels[~valid.astype(bool)] != 0).any()):
        raise ValueError("Saved composed shape/ontology/U differs")
    full = {"image": source.copy(), "labels": np.zeros(shape, np.uint8), "validity": np.zeros(shape, bool)}
    full["image"][family.zs], full["labels"][family.zs], full["validity"][family.zs] = slab, labels, valid
    with np.load(folder/"raw.npz", allow_pickle=False) as data:
        raw_grid = data["images"].astype(np.float32)/65535.
        raw_grid[np.asarray(data["nonfinite"], bool)] = np.nan
        raw_labels = np.array(data["masks"])
    if (raw_grid.shape != (family.slices, family.crop["out_px"], family.crop["out_px"])
            or raw_labels.shape != raw_grid.shape or not np.isin(raw_labels, (0, 1, 2, 3)).all()):
        raise ValueError("Saved raw grid shape differs")
    raw_image = np.full(shape, np.nan, np.float32)
    raw_image[family.zs] = image_back(raw_grid, family.crop, shape[1:])
    nifti = _nifti_checks(folder, meta, geometry, full, raw_grid, raw_labels)
    return dict(full, raw_image=raw_image, folder=folder, meta=meta, geometry=geometry,
                bindings={"geometry_sha256": _sha(folder/"geometry.json"), "raw_npz_sha256": _sha(folder/"raw.npz"),
                          "generation_sha256": _sha(folder/"generation.json"), "nifti_checked": nifti})


def load_review_case(run_dir, dataset_root, alias, *, repo_root=None):
    """Load one TRAIN case and saved common-frame units; no model code is imported.

    ``units[arm][scenario]`` contains full-ZYX image, labels, validity and raw_image,
    plus folder/meta/geometry/bindings. Raw MRI is NaN outside the generated U.
    Missing or invalid units are retained in ``unit_errors`` rather than hidden.
    """
    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    run, cfg, _, original = _run(run_dir)
    if alias not in cfg["generation"]["patients"]:
        raise ValueError("Case is not in this run's declared TRAIN generation roster")
    cpu_cfg = load_cpu_config(repo_root=repo)
    path = training_sources(dataset_root, cpu_cfg)[alias]
    actual = _sha(path)
    cache = _read(run/"cache_report.json")
    if actual != cache["source_exports"][alias]["npz_sha256"] or _read(path.with_suffix(".json"))["npz_sha256"] != actual:
        raise ValueError("Source export/cache/sidecar binding differs")
    names = (*PRE_KEYS, "post_image", "label", "post_foreground", "post_support")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: np.array(data[key]) for key in names}
    shape = arrays["pre_image"].shape
    if any(arrays[key].shape != shape for key in names if key != "frame_affine"):
        raise ValueError("Source PRE/POST/labels/support do not share one frame")
    flag = cfg["generation"]["patients"][alias]["ret_flag"]
    family, commands = _family(arrays, cfg, flag, cfg["generation"]["command_text"][alias])
    recorded = {(row["arm"], row["case"], row["scenario"]): row for row in original.get("generation", [])}
    units, errors, bindings = {}, {}, {}
    for arm in cfg["training"]["arms"]:
        units[arm] = {}
        parent = run/"generation"/arm/alias
        try:
            saved = _read(parent/"family.json")
            if saved != family.record():
                raise ValueError("Saved PRE family differs from reconstructed input geometry")
            bindings[arm] = _sha(parent/"family.json")
        except (OSError, ValueError, KeyError) as error:
            for scenario in cfg["generation"]["scenario_ids"]:
                errors[arm+"/"+scenario] = f"{type(error).__name__}: {error}"
            continue
        for scenario in cfg["generation"]["scenario_ids"]:
            try:
                if (arm, alias, scenario) not in recorded:
                    raise ValueError("Unit is not recorded in the original completed run report")
                units[arm][scenario] = _unit(parent/scenario, family, commands[scenario], actual,
                                            recorded[(arm, alias, scenario)])
            except (OSError, ValueError, KeyError, IndexError) as error:
                errors[arm+"/"+scenario] = f"{type(error).__name__}: {error}"
    return {"alias": alias, "cfg": cfg, "arrays": arrays, "family": family, "units": units,
            "unit_errors": errors, "source_path": path, "source_sha256": actual,
            "bindings": {"source_npz_sha256": actual, "family_json_sha256": bindings}, "commands": commands}


def _reference_roi(case):
    family, arrays = case["family"], case["arrays"]
    zs = family.zs
    usable = (family.coverage[zs] & family.support[zs] & arrays["post_foreground"][zs].astype(bool)
              & arrays["post_support"][zs].astype(bool))
    erode = lambda x: ndimage.binary_erosion(x, structure=_FACE, border_value=0)
    core = family.core[zs]
    interior, voxels = erode(core), erode(core & usable)
    intended, count = int(interior.sum()), int(voxels.sum())
    missing = (intended-count)/intended if intended else 1.
    reason = "empty_intended_core" if not intended else "reference_roi_under500" if count < 500 else (
        "reference_missing_coverage_above5pct" if missing > .05 else "")
    roi, valid = np.zeros(family.core.shape, bool), np.zeros(family.core.shape, bool)
    roi[zs], valid[zs] = voxels, usable
    return roi, valid, {"roi_voxels": count, "intended_roi_voxels": intended,
                        "missing_coverage_fraction": missing, "input_na_reason": reason}


def _ret(labels, arrays, validity, flag):
    real, pred = arrays["label"] == 3, labels == 3
    spacing = np.linalg.norm(arrays["frame_affine"][:3, :3], axis=0)
    ml = float(np.prod(spacing))/1000
    observed = int(real.any())
    row = {"observed_ret_flag": observed, "declared_ret_flag": flag, "ret_predicted_ml": int(pred.sum())*ml,
           "ret_reference_ml": int(real.sum())*ml, "ret_dice": None, "ret_fp_ml": None,
           "ret_fp_components": None, "ret_dice_na_reason": ""}
    if flag != observed:
        row["ret_dice_na_reason"] = "counterfactual_ret_flag_differs_from_observed"
    elif not observed:
        row.update(ret_fp_ml=int(pred.sum())*ml, ret_fp_components=int(ndimage.label(pred, structure=_FULL)[1]),
                   ret_dice_na_reason="observed_ret_absent_report_FP_not_empty_Dice")
    elif (real & ~validity).any():
        row["ret_dice_na_reason"] = "official_ID3_outside_generated_U_or_z_extent"
    else:
        row["ret_dice"] = 2*int((pred & real).sum())/int(pred.sum()+real.sum())
    return row


def _metrics(case, name, scenario, image, labels, validity, raw=None):
    family, arrays = case["family"], case["arrays"]
    roi, usable, coverage = _reference_roi(case)
    row = {"case": case["alias"], "alias": case["alias"], "arm": name, "scenario": scenario,
           "track": "zero_TRAIN_real_POST_reference" if scenario == "zero" else "requested_counterfactual_reference_only",
           "status": "MEASURED", **coverage}
    valid = usable & np.isfinite(image) & np.isfinite(arrays["post_image"])
    for metric, function in (("mae", roi_mae), ("ssim", roi_ssim)):
        if coverage["input_na_reason"]:
            value, reason = None, coverage["input_na_reason"]
        else:
            value, reason = function(image, arrays["post_image"], roi, valid)
        row["common_core_"+metric], row["common_core_"+metric+"_na_reason"] = value, reason
        row[metric], row[metric+"_na_reason"] = value, reason
    flag = case["cfg"]["generation"]["patients"][case["alias"]]["ret_flag"]
    row.update(_ret(labels, arrays, validity, flag))
    outside = family.coverage & family.support & ~family.field
    row["outside_F_voxels"] = int(outside.sum())
    row["composed_outside_F_mae"], row["composed_outside_F_mae_na_reason"] = roi_mae(
        image, family.source, outside, validity & np.isfinite(image))
    row["composed_outside_F_ssim"], row["composed_outside_F_ssim_na_reason"] = roi_ssim(
        image, family.source, outside, validity & np.isfinite(image))
    preserved = (family.weight == 0) & family.coverage
    row["preserve_max"] = float(np.max(np.abs(image-family.source)[preserved])) if preserved.any() else None
    row["mechanical_preserve_within1e-6"] = row["preserve_max"] <= 1e-6 if row["preserve_max"] is not None else None
    if raw is not None:
        row["raw_outside_F_mae"], row["raw_outside_F_mae_na_reason"] = roi_mae(
            raw, family.source, outside, validity & np.isfinite(raw))
        row["raw_outside_F_ssim"], row["raw_outside_F_ssim_na_reason"] = roi_ssim(
            raw, family.source, outside, validity & np.isfinite(raw))
        envelope = family.conditions[scenario].R_valid
        voxel_ml = float(np.prod(family.spacing))/1000
        for cls, prefix in ((1, "synthetic_cavity"), (3, "synthetic_ret")):
            mask = (labels == cls) & validity
            count = int(mask.sum())
            row[prefix+"_ml"] = count*voxel_ml
            row[prefix+"_components"] = int(ndimage.label(mask, structure=_FULL)[1])
            row[prefix+"_containment"] = int((mask & envelope).sum())/count if count else None
    return row


def _case_rows(case):
    arrays, family = case["arrays"], case["family"]
    copy_mask = np.where(family.coverage, arrays["pre_label"], 0).astype(np.uint8)
    rows = [_metrics(case, "PRE_copy", "zero", arrays["pre_image"], copy_mask, family.coverage),
            _metrics(case, "source_initialization", "zero", family.source, np.zeros_like(copy_mask), family.coverage)]
    for arm in case["cfg"]["training"]["arms"]:
        for scenario in case["cfg"]["generation"]["scenario_ids"]:
            unit = case["units"][arm].get(scenario)
            if unit is None:
                rows.append({"case": case["alias"], "arm": arm, "scenario": scenario, "status": "INVALID_OR_MISSING_UNIT",
                             "reason": case["unit_errors"].get(arm+"/"+scenario, "missing unit")})
            else:
                rows.append(_metrics(case, arm, scenario, unit["image"], unit["labels"], unit["validity"], unit["raw_image"]))
    for row in rows:
        if row.get("status") != "MEASURED" or row["arm"] in ("PRE_copy", "source_initialization"):
            continue
        for baseline in rows[:2]:
            key = "PRE_copy" if baseline["arm"] == "PRE_copy" else "source"
            a, b = baseline["common_core_mae"], row["common_core_mae"]
            row["mae_gain_over_"+key] = a-b if a is not None and b is not None else None
            a, b = baseline["common_core_ssim"], row["common_core_ssim"]
            row["ssim_gain_over_"+key] = b-a if a is not None and b is not None else None
    return rows


def review_completed_run(run_dir, dataset_root, output_dir, *, repo_root=None, say=print, on_case=None):
    """Write immutable CPU-only metrics.csv/report.json, preserving all attempted units and NA reasons."""
    output = Path(output_dir).resolve()
    run, cfg, identity, original = _run(run_dir)
    if output == run or output.is_relative_to(run):
        raise ValueError("Review output must be outside the immutable original run")
    if output.exists():
        raise FileExistsError("Review output exists; choose a new review tag")
    output.mkdir(parents=True)
    rows, cases = [], {}
    for alias in cfg["generation"]["patients"]:
        say(f"CPU review {alias}: reading saved volumes; no model execution")
        try:
            case = load_review_case(run, dataset_root, alias, repo_root=repo_root)
            rows.extend(_case_rows(case))
            family = case["family"]
            cases[alias] = {"status": "LOADED", "source_sha256": case["source_sha256"], "bindings": case["bindings"],
                            "shape_zyx": list(family.core.shape), "frame_affine": family.frame_affine.tolist(),
                            "slice_start": family.start, "slice_count": family.slices, "levels_PRE": list(family.levels),
                            "unit_errors": case["unit_errors"],
                            "units": {arm: {name: {"folder": str(u["folder"].relative_to(run)), "bindings": u["bindings"]}
                                             for name, u in units.items()} for arm, units in case["units"].items()}}
            if on_case is not None:
                on_case(case)
        except (OSError, ValueError, KeyError, IndexError) as error:
            reason = f"{type(error).__name__}: {error}"
            cases[alias] = {"status": "FAILED_SOURCE_OR_GEOMETRY_BINDING", "reason": reason}
            for arm in cfg["training"]["arms"]:
                for scenario in cfg["generation"]["scenario_ids"]:
                    rows.append({"case": alias, "arm": arm, "scenario": scenario, "status": "INVALID_CASE", "reason": reason})
    report = _safe({"version": "text3d-posthoc-review-v1", "scope": "POSTHOC_EXISTING_TRAIN_OUTPUTS_NO_MODEL_EXECUTION",
                    "status": "COMPLETE" if all(c["status"] == "LOADED" and not c["unit_errors"] for c in cases.values())
                    else "COMPLETE_WITH_INVALID_OR_MISSING_INPUTS", "original_run": str(run),
                    "identity_sha256": identity["identity_sha256"], "original_report_sha256": _sha(run/"report.json"),
                    "original_run_status": original.get("status"), "cases": cases, "metric_rows": rows,
                    "metric_conventions": {"MAE": "normalized[0,1] image intensity, lower is better",
                                           "SSIM": "axial2D7x7 uniform window, data_range1,k1.01,k2.03,valid erosion3px",
                                           "reference_ROI": "six-neighbour interior(PREcoreIDs1/3 intersect U/pre/post support)",
                                           "coverage": "NA below500voxels or above5pct missing interior; sameROI for all arms/copies",
                                           "Dice": "official POST ID3 only, allGT must lie inU; absentGT reportsFP not emptyDice"},
                    "limitations": ["Only two TRAIN patients/one seed; no held-out or clinical quality claim or new promotion gate.",
                                    "Requested condition is counterfactual; similarity to real POST is optional reference only.",
                                    "Legacy weak C_ref is not full cavity ground truth; no cavity-truth Dice is computed.",
                                    "Composed preservation is imposed by anchoring, not proof of learned anatomy.",
                                    "No repeat generation is available here, so MRI sensitivity thresholds cannot be certified."]})
    columns = sorted({key for row in report["metric_rows"] for key in row})
    with (output/"metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(report["metric_rows"])
    with (output/"report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return report
