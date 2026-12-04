"""Train-only source audit and source-QC selection for the RAM 2 pilot.

Patient mappings, DICOM free text and source paths are written only below the
caller's private output directory. Public reports contain aliases and counts.
"""

import csv
import json
import re
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pydicom

from rhuh_qc.dicom import _dicom_members, load_dicom_zip
from rhuh_qc.intensity import foreground_mask, percentile_window
from rhuh_qc.nifti import assert_same_grid, checked_image, checked_labels

from .manifest import canonical_json, file_sha256, write_once_json
from .scaffold_conditioning_io import write_checked_nifti

DATASET_DEFAULTS = {
    "nifti_subdir": "PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1",
    "dicom_subdir": "GC_manifest_RHUH-GBM_20260326",
    "experiment_subdir": "synthesis/EXP-2026-001",
    "post_visit": "1",
    "pre_visit": "0",
}
QC_COLUMNS = ("reader_id", "case", "decision", "reason")
QC_DECISIONS = {"REFERENCE_ELIGIBLE", "UNCERTAIN", "SOURCE_REVIEW"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_hash(value):
    import hashlib

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _write_bytes_once(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"{path.name}: existing audit artifact differs")
    else:
        partial = path.with_name(path.name + ".partial")
        partial.write_bytes(payload)
        partial.replace(path)
    return file_sha256(path)


def _canonical_case(image_path, label_path):
    image = checked_image(image_path)
    label = checked_image(label_path)
    unit_note = assert_same_grid(image, label, allow_unknown_image_units=True)
    original_labels, ids, _ = checked_labels(label)
    if not {int(x) for x in ids}.issubset({0, 1, 2, 3}):
        raise ValueError("Source label IDs must be within 0, 1, 2 and 3")
    del original_labels
    image = nib.as_closest_canonical(image)
    label = nib.as_closest_canonical(label)
    if image.shape != label.shape or not np.allclose(image.affine, label.affine, atol=1e-5):
        raise ValueError("Canonical source image and label grids differ")
    spacing_xyz = nib.affines.voxel_sizes(image.affine)
    if (nib.aff2axcodes(image.affine) != ("R", "A", "S")
            or not np.allclose(spacing_xyz, 1.0, atol=1e-5)
            or not np.allclose(image.affine[:3, :3], np.diag(spacing_xyz), atol=1e-5)):
        raise ValueError("RAM 2 source pilot requires an axis-aligned canonical RAS 1 mm grid")
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Source MRI contains NaN or Inf")
    labels = np.asanyarray(label.dataobj).astype(np.uint8)
    brain, background = foreground_mask(values)
    if not brain.any():
        raise ValueError("Source MRI foreground is empty")
    result = {
        "image": np.transpose(values, (2, 1, 0)),
        "label": np.transpose(labels, (2, 1, 0)),
        "brain": np.transpose(brain, (2, 1, 0)),
        "affine": np.asarray(image.affine, float),
        "spacing": tuple(float(x) for x in spacing_xyz[::-1]),
    }
    metadata = {
        "shape_xyz": list(image.shape), "affine": image.affine.tolist(),
        "spacing_xyz": [float(x) for x in spacing_xyz], "orientation": "RAS",
        "background": background, "foreground_voxels": int(brain.sum()),
        "ret_ml": float((labels == 3).sum()) * abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000,
        "label_ids": [int(x) for x in ids], "unit_note": unit_note,
    }
    return result, metadata


def load_case(record, dataset_root=None):
    """Read a manifest record into canonical RAS ZYX arrays without clipping."""
    paths = {}
    for name in ("image_path", "label_path"):
        path = Path(record[name])
        if not path.is_absolute():
            if dataset_root is None:
                raise ValueError("dataset_root is required for a portable source record")
            path = Path(dataset_root) / path
        paths[name] = path
    for key, name in (("image_path", "image"), ("label_path", "label")):
        if file_sha256(paths[key]) != record["hashes"][name]:
            raise ValueError(f"{record['case']}: source {name} hash changed")
    arrays, metadata = _canonical_case(paths["image_path"], paths["label_path"])
    for name in ("shape_xyz", "affine", "spacing_xyz", "background", "ret_ml"):
        if metadata[name] != record[name]:
            raise ValueError(f"{record['case']}: source {name} differs from the audit")
    return arrays


def _qc_image(path, image_zyx, brain_zyx, spacing_zyx, title):
    """Nine source-only index-plane previews with physical pixel aspect."""
    from matplotlib.figure import Figure

    positions = []
    bounds = []
    for axis in range(3):
        occupied = np.flatnonzero(brain_zyx.any(axis=tuple(i for i in range(3) if i != axis)))
        low, high = int(occupied.min()), int(occupied.max())
        bounds.append(slice(max(0, low - 3), min(image_zyx.shape[axis], high + 4)))
        positions.append([round(low + f * (high - low)) for f in (0.25, 0.5, 0.75)])
    lo, hi = percentile_window(image_zyx, brain_zyx, (1, 99))
    if hi <= lo:
        hi = lo + 1.0
    fig = Figure(figsize=(10, 10), facecolor="white")
    axes = fig.subplots(3, 3)
    names = ("Axial", "Coronal", "Sagittal")
    for row in range(3):
        for axis, ax in enumerate(axes[row]):
            index = positions[axis][row]
            slices = list(bounds)
            slices[axis] = index
            plane = image_zyx[tuple(slices)]
            retained_axes = [i for i in range(3) if i != axis]
            if axis < 2:
                plane = plane[:, ::-1]
            ax.imshow(plane, cmap="gray", origin="lower", vmin=lo, vmax=hi,
                      aspect=spacing_zyx[retained_axes[0]] / spacing_zyx[retained_axes[1]],
                      interpolation="nearest")
            ax.set_title(f"{names[axis]} | index {index}", fontsize=9)
            ax.set_axis_off()
    fig.suptitle(title + " | source-only technical QC", fontsize=13)
    fig.text(0.5, 0.018,
             f"Source window [{lo:.4g}, {hi:.4g}]. Three levels selected from source foreground extent.\n"
             "R is screen-left in axial/coronal views. Native candidates retain oblique geometry.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=120)
    fig.clear()
    return _write_bytes_once(path, stream.getvalue())


def _dicom_candidates(patient_dir, post_visit, dataset_root):
    """Private sampled-header inventory, selected by existing chronological visit convention."""
    tags = ["StudyInstanceUID", "StudyDate", "SeriesDescription", "SeriesNumber", "MRAcquisitionType",
            "Rows", "Columns", "PixelSpacing", "SliceThickness", "SpacingBetweenSlices",
            "ImageOrientationPatient", "ContrastBolusAgent", "ContrastBolusVolume"]
    sampled = []
    for path in sorted(patient_dir.rglob("*.zip")) if patient_dir.is_dir() else []:
        with ZipFile(path) as archive:
            members = _dicom_members(archive)
            if not members:
                continue
            with archive.open(members[0]) as stream:
                ds = pydicom.dcmread(stream, stop_before_pixels=True, specific_tags=tags)
        sampled.append((path, ds, len(members)))
    studies = {}
    for _, ds, _ in sampled:
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(getattr(ds, "StudyDate", "")))
    if any(len(dates) != 1 or not re.fullmatch(r"\d{8}", next(iter(dates))) for dates in studies.values()):
        return [], "AMBIGUOUS_STUDY_TIMING"
    ordered = sorted(studies, key=lambda uid: (next(iter(studies[uid])), uid))
    visit = int(post_visit)
    if visit < 0 or visit >= len(ordered):
        return [], "NO_MATCHING_CHRONOLOGICAL_STUDY"
    selected = []
    for path, ds, count in sampled:
        description = str(getattr(ds, "SeriesDescription", ""))
        if str(ds.StudyInstanceUID) != ordered[visit] or "T1" not in description.upper():
            continue
        selected.append({
            "path": path.resolve().relative_to(dataset_root).as_posix(),
            "sha256": file_sha256(path), "dicom_files": count,
            "description": description, "series_number": int(getattr(ds, "SeriesNumber", -1)),
            "acquisition_type": str(getattr(ds, "MRAcquisitionType", "")),
            "pixel_spacing": [float(x) for x in getattr(ds, "PixelSpacing", [])],
            "slice_thickness": float(getattr(ds, "SliceThickness", 0)),
            "spacing_between_slices": float(getattr(ds, "SpacingBetweenSlices", 0)),
            "contrast_agent": str(getattr(ds, "ContrastBolusAgent", "")),
            "contrast_volume": str(getattr(ds, "ContrastBolusVolume", "")),
        })
    selected.sort(key=lambda x: ("+C" not in x["description"].upper(), x["series_number"], x["path"]))
    return selected[:2], "CHRONOLOGICAL_STUDY_INDEX"


def _case_paths(nifti_root, patient, settings):
    post = nifti_root / patient / settings["post_visit"]
    pre = nifti_root / patient / settings["pre_visit"]
    return {
        "image": post / f"{patient}_{settings['post_visit']}_t1ce.nii.gz",
        "label": post / f"{patient}_{settings['post_visit']}_segmentations.nii.gz",
        "pre_image": pre / f"{patient}_{settings['pre_visit']}_t1ce.nii.gz",
    }


def _source_report(manifest, output_dir):
    report = {"status": "OK", "phase": "source_audit", "train_cases": len(manifest["cases"]),
              "target": manifest["identity"]["target"], "target_source_status": "SOURCE_UNRESOLVED",
              "native_candidates": len(manifest["native_candidates"]),
              "native_valid": sum(x["status"] == "OK" for x in manifest["native_candidates"]),
              "manifest": "source/manifest.json",
              "manifest_sha256": file_sha256(output_dir / "source/manifest.json"),
              "qc_template": "source/qc_template.csv", "review_required": True}
    write_once_json(output_dir / "source/report.json", report)
    return report


def source_audit(dataset_root, output_dir, cfg, say=print):
    """Audit only accepted train sources; write a private manifest and source-QC forms."""
    dataset_root, output_dir = Path(dataset_root).resolve(), Path(output_dir).resolve()
    folder = output_dir / "source"
    settings = {**DATASET_DEFAULTS, **cfg.get("dataset", {})}
    target = cfg.get("target", "T08")
    experiment = dataset_root / settings["experiment_subdir"]
    split_path = experiment / "split/split.json"
    policy_path = experiment / "registration_policy/acceptance_policy_v1.json"
    split, policy = _read(split_path), _read(policy_path)
    patients = sorted(set(split["roles"]["train"]["patients"]) - set(policy["excluded_training"]))
    if any(not isinstance(patient, str) or not re.fullmatch(r"RHUH-\d{4}", patient) for patient in patients):
        raise ValueError("Training patient IDs must use the RHUH-0000 naming convention")
    if len(patients) != int(cfg.get("expected_train_cases", 24)):
        raise ValueError("Accepted training count differs from the source-audit configuration")
    names = {f"T{i:02d}": patient for i, patient in enumerate(patients, 1)}
    if target not in names:
        raise ValueError("Target alias is outside the accepted training cohort")
    paths = {case: _case_paths(dataset_root / settings["nifti_subdir"], p, settings)
             for case, p in names.items()}
    sources = {case: {kind: {"path": path.resolve().relative_to(dataset_root).as_posix(),
                            "sha256": file_sha256(path)}
                      for kind, path in files.items()} for case, files in paths.items()}
    candidates, candidate_selection = _dicom_candidates(
        dataset_root / settings["dicom_subdir"] / names[target], settings["post_visit"], dataset_root)
    identity = {"format": "RAM2-source-v1", "settings": settings, "target": target,
                "split_sha256": file_sha256(split_path), "policy_sha256": file_sha256(policy_path),
                "sources": sources, "candidates": candidates, "candidate_selection": candidate_selection,
                "module_sha256": file_sha256(__file__)}
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        saved = _read(manifest_path)
        if saved["identity"] != identity:
            raise FileExistsError("Source audit identity changed; use a new run directory")
        for name, digest in saved["artifacts"].items():
            if file_sha256(output_dir / name) != digest:
                raise ValueError(f"Saved source artifact changed: {name}")
        return _source_report(saved, output_dir)
    records, artifacts = {}, {}
    for case, patient in names.items():
        file_paths = paths[case]
        arrays, metadata = _canonical_case(file_paths["image"], file_paths["label"])
        record = {
            "case": case, "patient": patient,
            "image_path": sources[case]["image"]["path"], "label_path": sources[case]["label"]["path"],
            "pre_image_path": sources[case]["pre_image"]["path"],
            "hashes": {kind: value["sha256"] for kind, value in sources[case].items()}, **metadata,
        }
        records[case] = record
        image_path = folder / "qc_images" / f"{case}.png"
        artifacts[image_path.relative_to(output_dir).as_posix()] = _qc_image(
            image_path, arrays["image"], arrays["brain"], arrays["spacing"], case)
        say(f"Source audit {case}: geometry valid; rET {metadata['ret_ml']:.3f} mL")
    native = []
    for index, candidate in enumerate(candidates, 1):
        name = f"{target}_C{index:02d}"
        entry = dict(candidate, case=name)
        try:
            image = load_dicom_zip(dataset_root / candidate["path"])
            path = folder / "native_candidates" / f"{name}.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            arrays = np.transpose(np.asanyarray(image.dataobj), (2, 1, 0))
            artifacts[path.relative_to(output_dir).as_posix()] = write_checked_nifti(
                path, arrays, image.affine, np.float32)
            entry.update(status="OK", shape=list(image.shape), affine=image.affine.tolist(),
                         spacing_xyz=nib.affines.voxel_sizes(image.affine).tolist())
            canonical = nib.as_closest_canonical(image)
            values = canonical.get_fdata(dtype=np.float32)
            brain, _ = foreground_mask(values)
            preview = folder / "native_candidates" / f"{name}.png"
            artifacts[preview.relative_to(output_dir).as_posix()] = _qc_image(
                preview, np.transpose(values, (2, 1, 0)), np.transpose(brain, (2, 1, 0)),
                tuple(nib.affines.voxel_sizes(canonical.affine)[::-1]), name)
        except (ValueError, OSError) as exc:
            entry.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        native.append(entry)
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=QC_COLUMNS)
    writer.writeheader()
    writer.writerows({"reader_id": "", "case": case, "decision": "", "reason": ""} for case in names)
    template = folder / "qc_template.csv"
    if not template.exists():
        _write_bytes_once(template, text.getvalue().encode("utf-8"))
    manifest = {"identity": identity, "cases": records, "native_candidates": native,
                "target_source_status": "SOURCE_UNRESOLVED", "artifacts": artifacts}
    write_once_json(manifest_path, manifest)
    return _source_report(manifest, output_dir)


def import_qc_and_freeze(output_dir, csv_paths, cfg):
    """Freeze six source-only controls after two complete independent QC forms."""
    import hashlib

    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "source/manifest.json"
    manifest = _read(manifest_path)
    if file_sha256(manifest_path) != _read(output_dir / "source/report.json")["manifest_sha256"]:
        raise ValueError("Source manifest changed after completion")
    records = manifest["cases"]
    cohort_settings = cfg.get("cohort", {})
    expected_counts = {"calibration_positive": 1, "calibration_negative": 1,
                       "evaluation_positive": 2, "evaluation_negative": 2}
    if any(cohort_settings.get(name, value) != value for name, value in expected_counts.items()):
        raise ValueError("This frozen pilot supports exactly 1+/1- calibration and 2+/2- evaluation cases")
    target = cfg.get("target", "T08")
    if target != manifest["identity"]["target"]:
        raise ValueError("Target differs from the source audit")
    decisions, inputs = {}, []
    for path in map(Path, csv_paths):
        inputs.append(file_sha256(path))
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not set(QC_COLUMNS).issubset(reader.fieldnames or []):
                raise ValueError("QC CSV requires reader_id, case, decision and reason columns")
            for raw in reader:
                row = {key: str(raw.get(key, "") or "").strip() for key in QC_COLUMNS}
                if (not row["reader_id"] or row["case"] not in records
                        or row["decision"] not in QC_DECISIONS or not row["reason"]):
                    raise ValueError("Every QC row needs a reader ID, known case, decision and reason")
                key = (row["reader_id"], row["case"])
                if key in decisions:
                    raise ValueError("Duplicate QC decision for one reader and case")
                decisions[key] = row
    readers = sorted({reader for reader, _ in decisions})
    if len(readers) != 2 or len(decisions) != 2 * len(records):
        raise ValueError("QC needs exactly two distinct readers with all source cases reviewed")
    rows = [decisions[(reader, case)] for reader in readers for case in sorted(records)
            if (reader, case) in decisions]
    if len(rows) != 2 * len(records):
        raise ValueError("Each QC reader must review every source case")
    qc_hash = _json_hash(rows)
    salt = cohort_settings.get("selection_salt", cfg.get("selection_salt", "RAM2-20261204"))
    identity = {"manifest_sha256": file_sha256(manifest_path), "qc_sha256": qc_hash,
                "inputs": sorted(inputs), "target": target, "selection_salt": salt}
    cohort_path = output_dir / "cohort.json"
    if cohort_path.exists():
        old = _read(cohort_path)
        if old["identity"] != identity:
            raise FileExistsError("A different QC cohort is already frozen; use a new run")
        return old
    eligible = [case for case in sorted(records) if case != target and all(
        decisions[(reader, case)]["decision"] == "REFERENCE_ELIGIBLE" for reader in readers)]
    positive = [case for case in eligible if records[case]["ret_ml"] > 0]
    negative = [case for case in eligible if records[case]["ret_ml"] == 0]
    if len(positive) < 3 or len(negative) < 3:
        report = {"status": "INSUFFICIENT_REFERENCE_COHORT", "target": target, "calibration": [],
                  "evaluation": [], "eligible_positive": len(positive), "eligible_negative": len(negative),
                  "identity": identity}
        write_once_json(output_dir / "source" / f"qc_attempt_{qc_hash[:12]}.json", report)
        return report
    def order(case):
        return hashlib.sha256(f"{salt}|{case}".encode()).hexdigest(), case

    smallest = min(positive, key=lambda case: (records[case]["ret_ml"], case))
    second = min((case for case in positive if case != smallest), key=order)
    calibration_positive = min((case for case in positive if case not in (smallest, second)), key=order)
    negative.sort(key=order)
    report = {"status": "OK", "calibration": sorted([calibration_positive, negative[0]]),
              "evaluation": sorted([smallest, second, negative[1], negative[2]]), "target": target,
              "identity": identity, "readers": readers, "eligible_cases": eligible,
              "selection_salt": salt, "evaluation_smallest_ret_case": smallest}
    write_once_json(output_dir / "source/qc_import.json", {"identity": identity, "decisions": rows})
    write_once_json(cohort_path, report)
    return report
