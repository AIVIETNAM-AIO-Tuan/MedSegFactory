"""Private source and support checks for the authorized T12 SHIFT diagnostic.

No registration is fitted here. All sequences use the historical pre-derived
frame, with the recorded rigid point mapping for postoperative sources only.
Foreground and surface readouts are preprocessing proxies, not anatomy labels.
"""

import copy
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from rhuh_qc.intensity import border_background
from rhuh_qc.nifti import assert_same_grid, checked_image, checked_labels

from .core_signal import SEQUENCES, reproduces_export, sequences_in_frame
from .manifest import canonical_json, file_sha256


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _relative(path, root):
    return Path(path).resolve().relative_to(root).as_posix()


def _visit_paths(root, settings, patient, visit):
    folder = root / settings["nifti_subdir"] / patient / visit
    return {name: folder / f"{patient}_{visit}_{name}.nii.gz" for name in (*SEQUENCES, "segmentations")}


def _headers(paths, source_hashes):
    label = checked_image(paths["segmentations"])
    checked_labels(label)
    if label.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Source label must explicitly define millimetres")
    reference = checked_image(paths["t1ce"])
    assert_same_grid(reference, label, allow_unknown_image_units=True)
    if file_sha256(paths["t1ce"]) != source_hashes["t1ce"]:
        raise ValueError("Historical T1ce source hash changed")
    if file_sha256(paths["segmentations"]) != source_hashes["label"]:
        raise ValueError("Historical label source hash changed")
    rows = {}
    for name in SEQUENCES:
        image = checked_image(paths[name])
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{name}: numeric within-visit source grid differs from T1ce")
        unit_note = assert_same_grid(image, label, allow_unknown_image_units=True)
        values = image.get_fdata(dtype=np.float32)
        background = border_background(values)
        if background is None:
            raise ValueError(f"{name}: source background is not detectable")
        rows[name] = {
            "shape_xyz": list(image.shape), "affine_ras": image.affine.tolist(),
            "spacing_xyz_numeric": nib.affines.voxel_sizes(image.affine).tolist(),
            "orientation": "".join(nib.aff2axcodes(image.affine)),
            "qform_code": int(image.header["qform_code"]), "sform_code": int(image.header["sform_code"]),
            "image_unit": image.header.get_xyzt_units()[0], "label_unit": "mm", "unit_note": unit_note,
            "background": background, "source_foreground_voxels": int((values != background).sum()),
        }
    return rows


def _validate_frame(arrays, sidecar):
    expected = {"pre_image", "post_image", "pre_label", "label", "pre_foreground", "post_foreground", "post_support",
                "frame_affine"}
    if not expected.issubset(arrays):
        raise ValueError("Historical export lacks required arrays")
    shape = tuple(sidecar["frame"]["shape_xyz"])[::-1]
    if len(shape) != 3 or any(np.asarray(arrays[key]).shape != shape for key in expected - {"frame_affine"}):
        raise ValueError("Historical export array shape differs from frame")
    affine = np.asarray(arrays["frame_affine"], float)
    recorded = np.asarray(sidecar["frame"]["affine_ras"], float)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine, recorded, atol=1e-6, rtol=0)
            or not np.allclose(affine[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-6, rtol=0)):
        raise ValueError("SHIFT requires the recorded axis-aligned RAS 1 mm frame")
    for name in ("pre_foreground", "post_foreground", "post_support"):
        if np.asarray(arrays[name]).dtype != bool:
            raise ValueError("Historical support arrays must be boolean")
    for name in ("pre_image", "post_image"):
        if not np.isfinite(arrays[name]).all():
            raise ValueError("Historical image contains nonfinite values")
    for name in ("pre_label", "label"):
        labels = np.asarray(arrays[name])
        if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, (0, 1, 2, 3)).all():
            raise ValueError("Historical label IDs must be integers 0, 1, 2 and 3")
    registration = sidecar["registration"]
    matrix = np.asarray(registration["matrix_ras"], float)
    inverse = np.asarray(registration["inverse_matrix_ras"], float)
    if (registration["direction"] != "pre_point_to_post_point" or registration["transform_type"] != "Euler3D"
            or matrix.shape != (4, 4) or inverse.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.isfinite(inverse).all() or not np.allclose(matrix @ inverse, np.eye(4), atol=1e-6)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-6)
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)):
        raise ValueError("Historical rigid point mapping is invalid or has the wrong direction")


def support_summary(arrays):
    """Counts on frozen foreground, FOV and core fields; no cavity inference."""
    pre, post, fov = (np.asarray(arrays[name], bool) for name in
                      ("pre_foreground", "post_foreground", "post_support"))
    core = np.isin(arrays["pre_label"], (1, 3))
    zero = np.asarray(arrays["post_image"]) == 0
    return {
        "pre_foreground_voxels": int(pre.sum()), "post_foreground_voxels": int(post.sum()),
        "post_fov_voxels": int(fov.sum()), "pre_core_voxels": int(core.sum()),
        "pre_foreground_outside_post_fov": int((pre & ~fov).sum()),
        "pre_core_outside_post_fov": int((core & ~fov).sum()),
        "pre_foreground_without_post_foreground_inside_fov": int((pre & ~post & fov).sum()),
        "pre_core_without_post_foreground": int((core & ~post).sum()),
        "post_foreground_zero_after_window": int((zero & post & fov).sum()),
        "pre_core_valid_post_foreground_zero_after_window": int((core & zero & post & fov).sum()),
        "post_ret_outside_post_foreground": int(((arrays["label"] == 3) & ~post).sum()),
    }


def load_inputs(dataset_root, cfg):
    """Return historical arrays, raw-in-frame sequence pairs and PRIVATE provenance.

    No file is written. MRI units unknown in headers are explicitly linked to
    same-grid millimetre labels. No native-DICOM transform is inferred.
    """
    root = Path(dataset_root).resolve()
    settings, target = cfg["dataset"], cfg.get("target", "T12")
    experiment = root / settings["experiment_subdir"]
    split_path = experiment / "split/split.json"
    policy_path = experiment / "registration_policy/acceptance_policy_v1.json"
    split, policy = _read(split_path), _read(policy_path)
    patients = sorted(set(split["roles"]["train"]["patients"]) - set(policy["excluded_training"]))
    if any(not isinstance(patient, str) or not re.fullmatch(r"RHUH-\d{4}", patient) for patient in patients):
        raise ValueError("Malformed accepted training patient ID")
    aliases = {f"T{i:02d}": patient for i, patient in enumerate(patients, 1)}
    if target not in aliases:
        raise ValueError("Target is outside the accepted training cohort")
    patient = aliases[target]
    exported = experiment / settings.get("export_subdir", "export_v1/train")
    npz_path, sidecar_path = exported / f"{patient}.npz", exported / f"{patient}.json"
    sidecar = _read(sidecar_path)
    if sidecar["patient"] != patient or file_sha256(npz_path) != sidecar["npz_sha256"]:
        raise ValueError("Historical export identity/hash changed")
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    _validate_frame(arrays, sidecar)
    visits = {role: _visit_paths(root, settings, patient, visit) for role, visit in (("pre", "0"), ("post", "1"))}
    headers = {role: _headers(paths, sidecar["source_hashes"][role]) for role, paths in visits.items()}
    pre_sidecar = copy.deepcopy(sidecar)
    pre_sidecar["registration"]["matrix_ras"] = np.eye(4).tolist()
    sequences = {
        "pre": sequences_in_frame(visits["pre"], pre_sidecar),
        "post": sequences_in_frame(visits["post"], sidecar),
    }
    reproduction = {}
    for role in ("pre", "post"):
        view = {"post_image": arrays[f"{role}_image"], "post_foreground": arrays[f"{role}_foreground"],
                "post_support": np.ones(arrays["pre_image"].shape, bool) if role == "pre" else arrays["post_support"]}
        normalizer = copy.deepcopy(sidecar)
        normalizer["windows"]["post"] = sidecar["windows"][role]
        difference, same = reproduces_export(sequences[role], view, normalizer)
        if difference > 1e-6 or not same:
            raise ValueError(f"{role}: raw-in-frame T1ce does not reproduce the historical export")
        reproduction[role] = {"max_abs": difference, "foreground_equal": same}
        for name, (_, foreground) in sequences[role].items():
            headers[role][name]["frame_foreground_voxels"] = int(foreground.sum())
    paths = [npz_path, sidecar_path, split_path, policy_path]
    paths += [path for visit in visits.values() for path in visit.values()]
    normalization = {"method": "historical_per_visit_source_foreground_percentile_clip",
                     "percentiles": [1, 99], "windows": sidecar["windows"], "raw_sequence_clipping": False}
    provenance = {
        "case": target, "private_patient": patient,
        "files": {_relative(path, root): file_sha256(path) for path in paths},
        "frame": sidecar["frame"], "registration": sidecar["registration"],
        "global_qc": {name: sidecar.get(name) for name in ("qc_before_identity", "qc_after_rigid")},
        "headers": headers, "reproduction": reproduction, "support": support_summary(arrays),
        "normalization": normalization,
        "normalization_sha256": hashlib.sha256(canonical_json(normalization).encode("utf-8")).hexdigest(),
        "limitations": ["Patient mapping and input paths are private",
                        "Common numeric source grids do not prove anatomical sequence alignment",
                        "Unknown MRI units inherit the verified same-grid label millimetres",
                        "Foreground is a background-support proxy, not an expert brain contour",
                        "Stored rigid displacement is global alignment, not local brain shift",
                        "No mapping from native DICOM to these distributed NIfTIs is known"],
    }
    return arrays, sequences, provenance


def _stats(values):
    values = np.asarray(values, float)
    if not values.size:
        return {"voxels": 0, "median_signed_mm": None, "p05_signed_mm": None, "p95_signed_mm": None,
                "median_abs_mm": None, "p90_abs_mm": None, "outside_fraction": None}
    return {"voxels": int(values.size), "median_signed_mm": float(np.median(values)),
            "p05_signed_mm": float(np.percentile(values, 5)), "p95_signed_mm": float(np.percentile(values, 95)),
            "median_abs_mm": float(np.median(np.abs(values))), "p90_abs_mm": float(np.percentile(np.abs(values), 90)),
            "outside_fraction": float((values < 0).mean())}


def surface_summary(arrays, cfg):
    """Signed post-FG depth sampled on the frozen pre-FG boundary, a mask proxy.

    Positive lies inside post foreground; negative outside. Depth is measured
    between voxel centres, not the interpolated boundary or cortical tissue.
    No confidence interval or biological displacement claim is produced.
    """
    pre, post = (np.asarray(arrays[name], bool) for name in ("pre_foreground", "post_foreground"))
    affine = np.asarray(arrays["frame_affine"], float)
    if (pre.shape != post.shape or not pre.any() or not post.any()
            or not np.allclose(affine[:3, :3], np.eye(3), atol=1e-6)):
        raise ValueError("Surface proxy requires nonempty same-grid RAS 1 mm foreground masks")
    core = np.isin(arrays["pre_label"], (1, 3))
    if not core.any():
        raise ValueError("Surface proxy requires the preoperative core")
    boundary = pre & ~ndimage.binary_erosion(pre, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    depth = ndimage.distance_transform_edt(post) - ndimage.distance_transform_edt(~post)
    distance = ndimage.distance_transform_edt(~core)
    near_low = float(cfg["matching"].get("lesion_exclusion_mm", 5))
    far = float(cfg["matching"]["far_mm"])
    x_mm = affine[0, 0] * np.arange(pre.shape[2]) + affine[0, 3]
    midline = float(np.median(x_mm[np.nonzero(pre)[2]]))
    right = np.broadcast_to((x_mm >= midline)[None, None, :], pre.shape)
    bands = {"all": boundary, "proximal": boundary & (distance <= near_low),
             "near": boundary & (distance > near_low) & (distance <= far),
             "far": boundary & (distance > far)}
    groups = {name: {"all": _stats(depth[mask]), "left": _stats(depth[mask & ~right]),
                     "right": _stats(depth[mask & right])} for name, mask in bands.items()}
    return {"case": cfg.get("target", "T12"), "status": "SUPPORT_PROXY_ONLY", "units": "mm",
            "sign": "positive_inside_post_foreground_negative_outside",
            "boundary": "pre_foreground_inner_boundary_6_connected_voxels", "spacing_zyx_mm": [1., 1., 1.],
            "near_band_mm": [near_low, far], "near_interval": "lower_exclusive_upper_inclusive",
            "midline_R_mm": midline, "hemisphere_rule": "right_R_greater_equal_median_pre_foreground_R",
            "groups": groups,
            "limitations": ["Surface depths combine anatomy, preprocessing masks and residual alignment",
                            "Voxel-centre depths do not identify matching tissue or cortical displacement",
                            "Median R plane is an approximate hemisphere proxy, not an expert falx plane",
                            "Correlated surface voxels are not independent patients; no CI"]}
