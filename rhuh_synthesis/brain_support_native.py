"""Optional, provenance-bound native MRI reference candidates for user Colab.

The source support branch never depends on this prior QC being available.
No native/distributed correspondence or identity transform is guessed.
"""

import json
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np

from .brain_shift_audit import _checked
from .brain_support_figures import render_native
from .brain_support_registration import (
    fit_native_to_reference,
    sample_native_to_reference,
)
from .brain_support_roi import derive_brain_support
from .brain_support_sources import (
    _inside,
    _newline_hashes,
    canonical_sha256,
    file_sha256,
)
from .manifest import write_once_json
from .native_pilot_registration import validate_rigid
from .scaffold_conditioning_io import write_checked_nifti


def initial_native_pull(old_native_to_distributed, source_mode, role, original_pair_pull_ras=None):
    """Return current fixed RAS -> original native RAS; composition is ordered."""
    if source_mode not in ("export", "original") or role not in ("pre", "post"):
        raise ValueError("Unknown source mode/visit")
    inverse = np.linalg.inv(validate_rigid(old_native_to_distributed))
    if source_mode == "export" and role == "post":
        if original_pair_pull_ras is None:
            raise ValueError("Export POST requires its recorded original PRE-to-POST pull")
        return validate_rigid(inverse @ validate_rigid(original_pair_pull_ras))
    return inverse


def fov_coverage(fov, raw_support, labels, maximum_excluded_fraction=.05):
    """Full fixed raw support and each label are denominators, never fit ROI."""
    fov, raw, labels = np.asarray(fov), np.asarray(raw_support), np.asarray(labels)
    if (fov.shape != raw.shape or raw.shape != labels.shape or labels.ndim != 3
            or not np.isin(fov, (0, 1)).all() or not np.isin(raw, (0, 1)).all()
            or not np.isin(labels, (0, 1, 2, 3)).all()
            or not np.isfinite(maximum_excluded_fraction) or not 0 <= maximum_excluded_fraction < 1):
        raise ValueError("Invalid fixed-grid FOV/support/pathology or coverage threshold")
    output = {}
    for name, mask in [("raw_support", raw.astype(bool))] + [(f"label_{key}", labels == key) for key in (1, 2, 3)]:
        count = int(mask.sum())
        valid = int(np.count_nonzero(mask & fov.astype(bool)))
        fraction = (count-valid)/count if count else None
        output[name] = {"intended_voxels": count, "covered_voxels": valid, "excluded_fraction": fraction,
                        "status": "NA_EMPTY_TARGET" if not count else
                        "PASS" if fraction <= maximum_excluded_fraction else "FAIL",
                        "positive_disappeared_from_fov": bool(count and not valid)}
    return {"status": "PASS" if output["raw_support"]["status"] == "PASS" and
            all(row["status"] in ("PASS", "NA_EMPTY_TARGET") for row in output.values()) else "FAIL",
            "maximum_excluded_fraction": maximum_excluded_fraction, "denominators": output}


def _bound_metadata(preflight, alias, loaded, root, config):
    case = preflight["cases"][alias]
    if (alias not in config["native_cases"] or case["status"] != "READY"
            or case["patient"] != preflight["aliases"].get(alias)
            or loaded["case"] != alias or loaded["patient"] != case["patient"]
            or loaded["source_mode"] != preflight["source_mode"]):
        raise ValueError("Native alias/accepted TRAIN/source mode binding differs")
    hashes, metadata = {}, {}
    for key in ("manifest", "split", "policy"):
        row = preflight["metadata"][key]
        path = Path(row["path"])
        digest = file_sha256(path)
        value = json.loads(path.read_text(encoding="utf-8"))
        if (digest != row["raw_sha256"] or canonical_sha256(value) != row["canonical_sha256"]
                or config["source_fingerprints"][key] != row["canonical_sha256"]):
            raise ValueError("Current frozen source metadata fingerprint differs")
        hashes[str(path)] = digest
        metadata[key] = value
    accepted = sorted(set(metadata["split"]["roles"]["train"]["patients"])-set(metadata["policy"]["excluded_training"]))
    if {f"T{i:02d}": patient for i, patient in enumerate(accepted, 1)} != preflight["aliases"]:
        raise ValueError("Native alias map differs from full accepted TRAIN role")
    for role, record in metadata["split"]["roles"].items():
        if role != "train" and set(record["patients"]) & set(accepted):
            raise ValueError("Patient leakage across roles")
    expected_pair = case.get("sidecar", {}).get("registration", {}).get("matrix_ras")
    supplied_pair = loaded.get("original_pair_pull_ras")
    if ((expected_pair is None) != (supplied_pair is None) or (expected_pair is not None
            and not np.allclose(validate_rigid(expected_pair), validate_rigid(supplied_pair), atol=1e-8))):
        raise ValueError("Loaded original pair mapping differs from its source sidecar")

    def checked(path):
        result = _checked(path)
        hashes[str(path)] = file_sha256(path)
        return result

    identity = checked(root / "identity.json")
    folder = root / alias
    report = checked(folder / "report.json")
    source = checked(folder / "distributed_source_private.json")
    native_geometry = checked(folder / "native_geometry_private.json")
    if (report["identity"] != identity or report["case"] != alias or report["status"] != "COMPLETE_REVIEW_REQUIRED"
            or alias not in identity["config"]["cases"] or source["case"] != alias
            or source["private_patient"] != case["patient"] or report["native_sources"] != native_geometry):
        raise ValueError("Prior native root/case/source identity differs")
    dataset = identity["parent_config"]["dataset"]
    for name, relative in (("split", "split/split.json"), ("policy", "registration_policy/acceptance_policy_v1.json")):
        expected = identity[name+"_sha256"]
        if (expected not in _newline_hashes(Path(preflight["metadata"][name]["path"]))
                or source["files"][dataset["experiment_subdir"]+"/"+relative] != expected):
            raise ValueError("Prior native TRAIN-role fingerprint differs")
    bindings = {}
    for role, visit in (("pre", "0"), ("post", "1")):
        for name, suffix in (("t1ce", "t1ce"), ("label", "segmentations")):
            expected = (case["sidecar"]["source_hashes"][role][name] if "sidecar" in case else
                        case["hashes"][role]["image" if name == "t1ce" else "label"])
            if metadata["manifest"]["patients"][case["patient"]][role][name]["file_sha256"] != expected:
                raise ValueError("Current MRI/label binding differs from its frozen manifest")
            relative = f"{dataset['nifti_subdir']}/{case['patient']}/{visit}/{case['patient']}_{visit}_{suffix}.nii.gz"
            if source["files"][relative] != expected:
                raise ValueError("Prior native distributed MRI/label source binding differs")
        registration = report["registrations"][role+"_to_distributed"]
        if registration["mapping"] != "fixed_RAS_physical_point_to_moving_RAS_physical_point":
            raise ValueError("Prior registration direction is unavailable")
        matrix = validate_rigid(registration["matrix_ras"])
        if not np.allclose(matrix @ validate_rigid(registration["inverse_matrix_ras"]), np.eye(4), atol=1e-5):
            raise ValueError("Prior native pull/inverse disagree")
        transform_relative = f"transforms/{role}_to_distributed.json"
        transform_path = _inside(folder, transform_relative)
        if file_sha256(transform_path) != report["files"][transform_relative]:
            raise ValueError("Prior transform artifact hash differs")
        transform = checked(transform_path)
        if transform["identity"] != identity or transform["report"] != registration or not np.allclose(transform["matrix_ras"], matrix):
            raise ValueError("Prior native matrix/report binding differs")
        relative = f"native_original/{role}_t1ce.nii.gz"
        native_path = _inside(folder, relative)
        digest = file_sha256(native_path)
        if digest != report["files"][relative]:
            raise ValueError("Prior native MRI hash differs")
        hashes[str(native_path)] = digest
        native = native_geometry[role]["t1ce"]
        source_path = PurePosixPath(native["source_path_private"])
        parts = source_path.parts
        if source_path.is_absolute() or len(parts) < 3 or parts[1] != case["patient"] or ".." in parts:
            raise ValueError("Native decoded source patient binding differs")
        bindings[role] = {"path": native_path, "geometry": native, "old_pull": matrix}
    return bindings, hashes


def run_native_case(preflight, alias, loaded, native_root, output_folder, config):
    """Run optional same-visit candidates; real MRI execution belongs on Colab."""
    folder = Path(output_folder)
    if (folder / "native_report.json").exists():
        raise FileExistsError("Completed native output is immutable; use a new run")
    result = {"case": alias, "source_mode": preflight["source_mode"], "visits": {}, "files": {},
              "input_sha256_private": {}, "status": "NOT_AVAILABLE",
              "mapping": "current_fixed_RAS_to_original_native_RAS_pull",
              "limitations": ["Same-visit source bridge and clinical label alignment remain review-required",
                              "Native absence never invalidates source support; POST references are retrospective QC"]}
    if native_root is None:
        result["reason"] = "Optional prior native QC root was not supplied"
    else:
        try:
            bindings, hashes = _bound_metadata(preflight, alias, loaded, Path(native_root).resolve(), config)
            result["input_sha256_private"] = hashes
        except FileNotFoundError as exc:
            result["reason"] = "Missing optional prior native artifact: " + str(exc)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result.update(status="INVALID_SOURCE", reason=type(exc).__name__+": "+str(exc))
        else:
            for role in ("pre", "post"):
                visit = loaded["visits"][role]
                local, files = folder / role, {}
                local.mkdir(parents=True, exist_ok=True)
                try:
                    image, labels = visit["image"], visit["label"]
                    raw = derive_brain_support(image.get_fdata(dtype=np.float32), image.affine,
                        supplied_mask=visit["supplied_support"],
                        mask_affine=None if visit["supplied_support"] is None else image.affine,
                        recorded_background=visit["background"],
                        min_border_fraction=config["support"]["minimum_border_fraction"])["raw_support"]
                    native = nib.load(bindings[role]["path"])
                    geometry = bindings[role]["geometry"]
                    if (native.shape != tuple(geometry["shape_xyz"])
                            or not np.allclose(native.affine, geometry["affine_xyz_to_ras"], atol=1e-5)
                            or native.header.get_xyzt_units()[0] != "mm"):
                        raise ValueError("Native MRI header differs from its decoded source metadata")
                    initial = initial_native_pull(bindings[role]["old_pull"], loaded["source_mode"], role,
                                                  loaded.get("original_pair_pull_ras"))
                    registration = fit_native_to_reference(image, native, raw, labels, initial, config, config["seed"])
                    images = {}
                    for name, values, dtype in (("reference.nii.gz", np.asarray(image.dataobj), np.float32),
                                                ("reference_labels.nii.gz", labels, np.uint8),
                                                ("raw_support.nii.gz", raw, np.uint8)):
                        files[name] = write_checked_nifti(local / name, values.transpose(2, 1, 0), image.affine, dtype)
                    for name, arm in registration["arms"].items():
                        if "matrix_ras" not in arm or arm["status"] in ("FAILED", "REJECTED_AFFINE_BOUNDS"):
                            continue
                        try:
                            values, fov = sample_native_to_reference(native, image, arm["matrix_ras"])
                            arm["coverage"] = fov_coverage(fov, raw, labels,
                                config["native_alignment"]["maximum_excluded_fraction"])
                            arm["final_source_grid_coverage"] = arm["coverage"]["status"]
                            images[name] = values
                            for suffix, data, dtype in ((".nii.gz", values, np.float32), ("_fov.nii.gz", fov, np.uint8)):
                                filename = name+suffix
                                files[filename] = write_checked_nifti(local / filename, data.transpose(2, 1, 0), image.affine, dtype)
                        except (ValueError, RuntimeError, OSError) as exc:
                            arm["export_status"] = "FAILED"
                            arm["export_reason"] = type(exc).__name__+": "+str(exc)
                    figure = render_native(local, alias, role, image, labels, raw, images, registration["arms"])
                    files[figure["path"]] = file_sha256(local / figure["path"])
                    failed = (set(images) != {"original", "rigid", "affine"} or
                              any(arm.get("coverage", {}).get("status") == "FAIL" or arm.get("export_status") == "FAILED"
                                  for arm in registration["arms"].values()))
                    result["visits"][role] = dict(registration, status="COVERAGE_OR_EXPORT_FAIL" if failed else
                        "COMPLETE_REVIEW_REQUIRED", initial_pull_ras=initial.tolist(), figure=figure, files=files,
                        frame=visit["spatial_frame"], label_status="ORIGINAL_LABELS_FIXED_IN_REFERENCE_GRID")
                except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
                    result["visits"][role] = {"status": "FAILED", "reason": type(exc).__name__+": "+str(exc), "files": files}
                result["files"].update({role+"/"+name: digest for name, digest in files.items()})
            result["status"] = ("COMPLETE_REVIEW_REQUIRED" if all(row["status"] == "COMPLETE_REVIEW_REQUIRED"
                                for row in result["visits"].values()) else "PARTIAL_REVIEW_REQUIRED")
    folder.mkdir(parents=True, exist_ok=True)
    write_once_json(folder / "native_report.json", result)
    return result
