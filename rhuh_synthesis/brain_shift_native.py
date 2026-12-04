"""Private native-candidate sensitivity for the train-only T12 SHIFT audit.

The estimated transform is not recovered historical preprocessing provenance.
An attractive whole-head rigid registration does not identify surviving tissue.
"""

import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from scipy import ndimage

from rhuh_qc.dicom import _dicom_members, load_dicom_zip

from .geometry import euler_to_matrix, lps_to_ras_matrix, sitk_image
from .manifest import file_sha256, write_once_json


def candidate_header_inventory(patient_dir, dataset_root):
    """Sample one header per patient ZIP; native decoding validates all slices."""
    tags = ["StudyInstanceUID", "StudyDate", "StudyTime", "SeriesInstanceUID",
            "SeriesDescription", "SeriesNumber", "MRAcquisitionType", "Rows", "Columns",
            "PixelSpacing", "SliceThickness", "SpacingBetweenSlices", "ContrastBolusAgent",
            "Manufacturer", "ManufacturerModelName", "MagneticFieldStrength", "PixelBandwidth",
            "ImageType", "InPlanePhaseEncodingDirection", "DeviceSerialNumber", "StationName"]
    rows = []
    for path in sorted(Path(patient_dir).rglob("*.zip")):
        with ZipFile(path) as archive:
            members = _dicom_members(archive)
            if not members:
                continue
            with archive.open(members[0]) as stream:
                ds = pydicom.dcmread(stream, stop_before_pixels=True, specific_tags=tags)
        row = {name: str(getattr(ds, name, "")) for name in tags}
        row.update(path=path.resolve().relative_to(dataset_root).as_posix(),
                   sha256=file_sha256(path), dicom_files=len(members))
        rows.append(row)
    studies = {}
    for row in rows:
        studies.setdefault(row["StudyInstanceUID"], set()).add(row["StudyDate"])
    if any(not uid or len(dates) != 1 or not next(iter(dates)).isdigit()
           or len(next(iter(dates))) != 8 for uid, dates in studies.items()):
        raise ValueError("Patient DICOM studies have missing or ambiguous chronological dates")
    ordered = sorted(studies, key=lambda uid: (next(iter(studies[uid])), uid))
    dates = [next(iter(studies[uid])) for uid in ordered]
    if len(dates) != len(set(dates)):
        raise ValueError("Different studies share a date; chronological visit assignment is ambiguous")
    for row in rows:
        row["chronological_visit"] = ordered.index(row["StudyInstanceUID"])
    return rows


def select_native_candidates(rows):
    """Require one contrast-tagged 3D T1 per first two chronological studies."""
    selected = {}
    for role, visit in (("pre", 0), ("post", 1)):
        candidates = [row for row in rows if row["chronological_visit"] == visit
                      and row["MRAcquisitionType"].upper() == "3D"
                      and "T1" in row["SeriesDescription"].upper()
                      and bool(row["ContrastBolusAgent"].strip())]
        if len(candidates) != 1:
            raise ValueError(f"{role}: need exactly one contrast-tagged 3D T1 candidate")
        selected[role] = candidates[0]
    return selected


def native_reference(image, spacing_mm=2.0):
    """Axis-aligned RAS reference from *pre-native* voxel-centre bounding box."""
    if len(image.shape) != 3 or not np.isfinite(image.affine).all() or spacing_mm <= 0:
        raise ValueError("A finite 3D image and positive spacing are required")
    corners = np.array([[i, j, k] for i in (0, image.shape[0] - 1)
                        for j in (0, image.shape[1] - 1) for k in (0, image.shape[2] - 1)])
    world = nib.affines.apply_affine(image.affine, corners)
    low, high = world.min(axis=0), world.max(axis=0)
    size = np.ceil((high - low) / spacing_mm).astype(int) + 1
    affine = np.diag([spacing_mm] * 3 + [1.0])
    affine[:3, 3] = low
    ref = sitk_image(np.zeros(tuple(size), np.float32), affine)
    return ref, affine


def head_support(image):
    """Otsu/largest-component/fill proxy, never an anatomical skull/brain mask."""
    values = sitk.GetArrayFromImage(image)
    if not np.isfinite(values).all() or np.ptp(values) <= 0:
        raise ValueError("Native volume is nonfinite or constant")
    mask = sitk.GetArrayFromImage(sitk.OtsuThreshold(image, 0, 1, 128)).astype(bool)
    mask = ndimage.binary_closing(mask, iterations=2)
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("Native foreground proxy is empty")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = ndimage.binary_fill_holes(labels == np.argmax(sizes))
    result = sitk.GetImageFromArray(mask.astype(np.uint8))
    result.CopyInformation(image)
    return result


def _unit_scale(image, mask):
    values = sitk.GetArrayFromImage(image)
    valid = sitk.GetArrayFromImage(mask).astype(bool)
    low, high = np.percentile(values[valid], (1, 99))
    if high <= low:
        raise ValueError("Native head intensities have no spread")
    result = sitk.GetImageFromArray(((values - low) / (high - low)).astype(np.float32))
    result.CopyInformation(image)
    return result


def rigid_native_pair(pre_native, post_native, *, budget_seconds=240.0):
    """Two deterministic whole-head MI rigid starts; output fixed-pre -> moving-post.

    All point mappings are explicitly converted from ITK LPS to NIfTI RAS.
    No prior distributed-grid transform enters this native comparison.
    """
    ref, affine = native_reference(pre_native)
    fixed = sitk.Resample(sitk_image(pre_native.get_fdata(dtype=np.float32), pre_native.affine),
                          ref, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0)
    moving = sitk_image(post_native.get_fdata(dtype=np.float32), post_native.affine)
    # Give the moving image the same 2 mm voxel spacing without adopting pre FOV.
    moving_ref, _ = native_reference(post_native)
    moving = sitk.Resample(moving, moving_ref, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0)
    fixed_mask, moving_mask = head_support(fixed), head_support(moving)
    fixed_scaled, moving_scaled = _unit_scale(fixed, fixed_mask), _unit_scale(moving, moving_mask)
    began = time.perf_counter()
    attempts = []
    transforms = []
    old_threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        for name, mode in (("geometry", sitk.CenteredTransformInitializerFilter.GEOMETRY),
                           ("moments", sitk.CenteredTransformInitializerFilter.MOMENTS)):
            method = sitk.ImageRegistrationMethod()
            method.SetMetricAsMattesMutualInformation(32)
            method.SetMetricSamplingStrategy(method.RANDOM)
            method.SetMetricSamplingPercentage(0.20, seed=20261204)
            method.SetMetricFixedMask(fixed_mask)
            method.SetMetricMovingMask(moving_mask)
            method.SetInterpolator(sitk.sitkLinear)
            method.SetShrinkFactorsPerLevel([4, 2, 1])
            method.SetSmoothingSigmasPerLevel([2, 1, 0])
            method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=0.005,
                                                            numberOfIterations=100,
                                                            gradientMagnitudeTolerance=1e-6)
            method.SetOptimizerScalesFromPhysicalShift()
            initial = sitk.CenteredTransformInitializer(fixed_scaled, moving_scaled,
                                                        sitk.Euler3DTransform(), mode)
            method.SetInitialTransform(initial, inPlace=False)
            method.AddCommand(sitk.sitkIterationEvent,
                              lambda m=method: m.StopRegistration()
                              if time.perf_counter() - began >= budget_seconds else None)
            start = time.perf_counter()
            try:
                result = method.Execute(fixed_scaled, moving_scaled)
                evaluator = sitk.ImageRegistrationMethod()
                evaluator.SetMetricAsMattesMutualInformation(32)
                evaluator.SetMetricFixedMask(fixed_mask)
                evaluator.SetMetricMovingMask(moving_mask)
                evaluator.SetInterpolator(sitk.sitkLinear)
                evaluator.SetInitialTransform(result)
                metric = float(evaluator.MetricEvaluate(fixed_scaled, moving_scaled))
                attempts.append({"start": name, "status": "OK", "full_masked_negative_MI": metric,
                                 "optimizer_stop": method.GetOptimizerStopConditionDescription(),
                                 "seconds": time.perf_counter() - start})
                transforms.append((metric, result, name))
            except RuntimeError as exc:
                attempts.append({"start": name, "status": "FAILED", "reason": str(exc),
                                 "seconds": time.perf_counter() - start})
            if time.perf_counter() - began >= budget_seconds:
                break
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(old_threads)
    if not transforms:
        raise RuntimeError("All native rigid starts failed; retain native source review only")
    metric, transform, selected = min(transforms, key=lambda row: row[0])
    if transform.GetName() == "CompositeTransform":
        transform = sitk.Euler3DTransform(transform.GetBackTransform())
    ras = lps_to_ras_matrix(euler_to_matrix(transform))
    warped = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0)
    warped_mask = sitk.Resample(moving_mask, fixed, transform, sitk.sitkNearestNeighbor, 0)
    before_mask = sitk.Resample(moving_mask, fixed, sitk.Transform(3, sitk.sitkIdentity),
                               sitk.sitkNearestNeighbor, 0)
    fm = sitk.GetArrayFromImage(fixed_mask).astype(bool)
    def overlap(mask_image):
        pm = sitk.GetArrayFromImage(mask_image).astype(bool)
        return float(2 * np.count_nonzero(fm & pm) / (fm.sum() + pm.sum()))
    arrays = {"pre": sitk.GetArrayFromImage(fixed), "post_registered": sitk.GetArrayFromImage(warped),
              "post_identity": sitk.GetArrayFromImage(sitk.Resample(
                  moving, fixed, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0)),
              "pre_head_support": fm.astype(np.uint8),
              "post_head_support": sitk.GetArrayFromImage(warped_mask)}
    info = {"status": "CANDIDATE_SENSITIVITY_NOT_HISTORICAL_LINEAGE", "selected_start": selected,
            "mapping_direction": "native_pre_RAS_point_to_native_post_RAS_point",
            "matrix_ras": ras.tolist(), "inverse_matrix_ras": np.linalg.inv(ras).tolist(),
            "reference_affine_ras": affine.tolist(), "reference_shape_zyx": list(arrays["pre"].shape),
            "full_masked_negative_MI": metric, "attempts": attempts,
            "head_support_dice_identity": overlap(before_mask),
            "head_support_dice_rigid": overlap(warped_mask),
            "settings": {"spacing_mm": 2, "metric": "MattesMI32", "sampling": 0.20,
                         "seed": 20261204, "threads": 1, "iterations_per_level": 100,
                         "shrink": [4, 2, 1], "smoothing_mm": [2, 1, 0],
                         "budget_seconds": budget_seconds, "scale_clipping": False},
            "seconds": time.perf_counter() - began,
            "limitations": ["Head support is an Otsu image proxy, not skull segmentation",
                            "Whole-head alignment may still contain surgical, susceptibility or motion error",
                            "This transform is newly estimated, not recovered dataset preprocessing"]}
    return arrays, info


def _save_nifti(path, image):
    if path.exists():
        raise FileExistsError("Native audit artifact already exists")
    nib.save(image, path)
    return file_sha256(path)


def _preview(path, arrays):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 10), facecolor="white")
    axes = fig.subplots(3, 3)
    centre = np.array(arrays["pre"].shape) // 2
    for row, key in enumerate(("pre", "post_identity", "post_registered")):
        image = arrays[key]
        valid = image > 0
        lo, hi = np.percentile(image[valid], (1, 99))
        for axis, ax in enumerate(axes[row]):
            plane = np.take(image, centre[axis], axis=axis)
            if axis < 2:
                plane = plane[:, ::-1]
            ax.imshow(plane, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            ax.set_title(f"{key} | {('axial', 'coronal', 'sagittal')[axis]}")
            ax.set_axis_off()
    fig.suptitle("T12 native contrast candidates | newly estimated whole-head rigid | 2 mm RAS")
    fig.text(0.5, 0.015, "Candidate lineage unresolved. Centre planes, not lesion-selected. "
             "R screen-left in axial/coronal. Independent source windows; no pathology labels.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=120)
    path.write_bytes(stream.getvalue())
    return file_sha256(path)


def run_native_candidate_audit(*, dataset_root, output_dir, repo_root,
                               parent_config_path="configs/experiments/EXP-2026-014-A1-SHIFT.json"):
    """Resolve train-only T12 and save a new private native sensitivity unit."""
    from .brain_shift_source import load_inputs

    root, out, repo = Path(dataset_root).resolve(), Path(output_dir).resolve(), Path(repo_root).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh native sensitivity directory")
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((repo / parent_config_path).read_text(encoding="utf-8"))
    if cfg["target"] != "T12":
        raise ValueError("This authorized native audit is T12-only")
    _, _, provenance = load_inputs(root, cfg)
    patient = provenance["private_patient"]
    dicom_dir = root / "GC_manifest_RHUH-GBM_20260326" / patient
    inventory = candidate_header_inventory(dicom_dir, root)
    selected = select_native_candidates(inventory)
    clinical_path = root / "clinical_data_TCIA_RHUH-GBM.csv"
    table = pd.read_csv(clinical_path)
    clinical = table.loc[table["Patient ID"] == patient]
    if len(clinical) != 1:
        raise ValueError("Cannot resolve unique clinical timing row for T12")
    days_to_surgery = float(clinical.iloc[0]["Days from earliest imaging to surgery "])
    pre_date = pd.to_datetime(selected["pre"]["StudyDate"], format="%Y%m%d")
    post_date = pd.to_datetime(selected["post"]["StudyDate"], format="%Y%m%d")
    day_difference = int((post_date - pre_date).days)
    source_records = {"case": "T12", "inventory": inventory, "selected": selected,
                      "historical_source": provenance,
                      "timing": {"clinical_csv_sha256": file_sha256(clinical_path),
                                 "surgery_days_after_earliest_imaging": days_to_surgery,
                                 "selected_post_days_after_earliest_imaging": day_difference,
                                 "postoperative_days_calendar_estimate": day_difference - days_to_surgery,
                                 "exact_surgery_MRI_hours_verified": False},
                      "lineage_search": {"patient_dicoms_nonzip_files": [p.relative_to(dicom_dir).as_posix()
                          for p in dicom_dir.rglob("*") if p.is_file() and p.suffix.lower() != ".zip"],
                          "distributed_patient_transform_files": [],
                          "status": "NO_PER_VOLUME_NATIVE_TO_DISTRIBUTED_TRANSFORM_FOUND"}}
    nifti_patient = root / cfg["dataset"]["nifti_subdir"] / patient
    source_records["lineage_search"]["distributed_patient_transform_files"] = [
        p.relative_to(nifti_patient).as_posix() for p in nifti_patient.rglob("*")
        if p.is_file() and not p.name.endswith(".nii.gz")]
    write_once_json(out / "sources_private.json", source_records)
    native, files = {}, {}
    for role, record in selected.items():
        image = load_dicom_zip(root / record["path"])
        if not np.isfinite(image.get_fdata(dtype=np.float32)).all():
            raise ValueError("Decoded native candidate contains nonfinite values")
        native[role] = image
        name = f"{role}_native_candidate.nii.gz"
        files[name] = _save_nifti(out / name, image)
        record["native_geometry"] = {"shape_xyz": list(image.shape), "affine_ras": image.affine.tolist(),
                                     "spacing_xyz_mm": nib.affines.voxel_sizes(image.affine).tolist()}
    write_once_json(out / "decoded_sources_private.json", source_records)
    arrays, registration = rigid_native_pair(native["pre"], native["post"])
    affine = np.asarray(registration["reference_affine_ras"])
    for name, values in arrays.items():
        image = nib.Nifti1Image(values.transpose(2, 1, 0), affine)
        image.header.set_xyzt_units("mm")
        image.set_qform(affine, 1)
        image.set_sform(affine, 1)
        rel = f"{name}_native_common.nii.gz"
        files[rel] = _save_nifti(out / rel, image)
    files["native_whole_head.png"] = _preview(out / "native_whole_head.png", arrays)
    write_once_json(out / "registration.json", registration)
    report = {"case": "T12", "patients": 1, "status": "NATIVE_CANDIDATE_SENSITIVITY_COMPLETED",
              "source_series_candidates": len(selected), "sampled_archives": len(inventory),
              "lineage_verified": False, "clinical_timing": source_records["timing"],
              "registration": registration, "files": files,
              "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "training_changed": False, "expert_masks_used": False}
    write_once_json(out / "report.json", report)
    return report
