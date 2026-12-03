"""Portable geometry and retryable NIfTI export for saved EXP-014-A1 units."""

import hashlib
import json
import uuid
from pathlib import Path

import nibabel as nib
import numpy as np

from .manifest import write_once_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_geometry(folder, env):
    """Save the full-frame source needed to reconstruct outside the generated Z slab."""
    folder = Path(folder)
    context = folder / "context.npz"
    if context.exists():
        raise FileExistsError(context)
    partial = folder / "context.partial.npz"
    np.savez_compressed(partial, source=np.asarray(env.source, np.float32))
    partial.replace(context)
    affine = np.asarray(env.frame_affine, float)
    crop = env.crop
    raw_mapping = np.diag([crop["pixel_mm"], crop["pixel_mm"], 1.0, 1.0])
    raw_mapping[:3, 3] = [crop["axes"][1]["start"] + .5 * crop["pixel_mm"] - .5,
                          crop["axes"][0]["start"] + .5 * crop["pixel_mm"] - .5, env.start]
    record = {
        "version": "EXP-014-A1-geometry-v1", "array_axes": "ZYX", "world": "RAS", "units": "mm",
        "frame_shape_zyx": list(env.support.shape), "frame_affine_xyz_to_ras": affine.tolist(),
        "spacing_xyz_mm": np.linalg.norm(affine[:3, :3], axis=0).tolist(),
        "slab_start": int(env.start), "slab_count": int(env.slices),
        "raw_grid_affine_xyz_to_ras": (affine @ raw_mapping).tolist(),
        "crop": {"out_px": int(crop["out_px"]), "pixel_mm": float(crop["pixel_mm"]),
                 "starts_yx": [float(a["start"]) for a in crop["axes"]],
                 "pixel_center_mapping": "start + (i + 0.5) * pixel_mm - 0.5"},
        "envelope_sha256": env.sha256(),
        "files": {name: digest(folder / name) for name in ("composed.npz", "context.npz")},
        "outside_generated_label_validity": False}
    write_once_json(folder / "geometry.json", record)
    return record


def write_checked_nifti(path, volume, affine, dtype):
    """Atomic per-file output, with voxel and world-coordinate readback before publication."""
    volume = np.transpose(np.asarray(volume, dtype=dtype), (2, 1, 0))
    path = Path(path)
    if path.exists():
        image = nib.load(path)
        if (image.shape != volume.shape or not np.array_equal(np.asanyarray(image.dataobj), volume)
                or not np.allclose(image.affine, affine, atol=1e-5)
                or image.header.get_xyzt_units()[0] != "mm"
                or int(image.header["qform_code"]) != 2 or int(image.header["sform_code"]) != 2
                or not np.allclose(image.get_qform(), affine, atol=1e-5)
                or not np.allclose(image.get_sform(), affine, atol=1e-5)):
            raise ValueError(f"{path.name}: existing NIfTI differs from its saved unit")
        return digest(path)
    image = nib.Nifti1Image(volume, affine)
    image.set_qform(affine, code=2)
    image.set_sform(affine, code=2)
    image.header.set_xyzt_units("mm")
    partial = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.partial.nii.gz")
    nib.save(image, partial)
    check = nib.load(partial)
    if (not np.array_equal(np.asanyarray(check.dataobj), volume)
            or not np.allclose(check.affine, affine, atol=1e-5)
            or not np.allclose(check.get_qform(), affine, atol=1e-5)
            or not np.allclose(check.get_sform(), affine, atol=1e-5)):
        raise ValueError(f"{path.name}: NIfTI roundtrip failed")
    partial.replace(path)
    return digest(path)


def export_unit(folder):
    """Read a completed unit's stored arrays only; retries verify existing files and fill missing ones."""
    folder = Path(folder)
    geometry_path = folder / "geometry.json"
    record = json.loads(geometry_path.read_text(encoding="utf-8"))
    if record["version"] != "EXP-014-A1-geometry-v1" or record["array_axes"] != "ZYX":
        raise ValueError("Unsupported unit geometry")
    for name, expected in record["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"{name}: saved source hash differs")
    affine = np.asarray(record["frame_affine_xyz_to_ras"], float)
    with np.load(folder / "context.npz") as data:
        image = np.asarray(data["source"], np.float32).copy()
    with np.load(folder / "composed.npz") as data:
        slab, labels, validity = data["image"], data["labels"], data["validity"]
    shape = tuple(record["frame_shape_zyx"])
    start, count = record["slab_start"], record["slab_count"]
    expected = (count, *shape[1:])
    if (image.shape != shape or slab.shape != expected or labels.shape != expected or validity.shape != expected
            or not 0 <= start < start + count <= shape[0]):
        raise ValueError("Stored array shape or slab extent differs from geometry")
    image[start:start + count] = slab
    mask, valid = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    mask[start:start + count] = labels
    valid[start:start + count] = validity
    target = folder / "nifti"
    target.mkdir(exist_ok=True)
    hashes = {}
    for name, volume, dtype in (("mri", image, np.float32), ("labels", mask, np.uint8),
                                ("validity", valid, np.uint8)):
        hashes[f"{name}.nii.gz"] = write_checked_nifti(target / f"{name}.nii.gz", volume, affine, dtype)
    report = {"status": "COMPLETE", "geometry_sha256": digest(geometry_path), "files": hashes}
    write_once_json(target / "export.json", report)
    return report
