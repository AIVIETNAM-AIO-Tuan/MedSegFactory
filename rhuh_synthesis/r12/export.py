"""NIfTI + NPZ output helpers (runtime contract §6): float32 MRI, uint8 masks and validity with one affine in both
qform and sform (code 2, mm), read back and compared before a file counts as written."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import common as CM


def write_nifti(path, volume_zyx, affine, *, label=False):
    import nibabel as nib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(volume_zyx)
    CM.require(a.ndim == 3 and np.isfinite(a).all(), f"{path.name}: expected a finite ZYX volume")
    img = nib.Nifti1Image(np.ascontiguousarray(a.transpose(2, 1, 0)), np.asarray(affine, np.float64))
    img.set_sform(np.asarray(affine, np.float64), code=2)
    img.set_qform(np.asarray(affine, np.float64), code=2)
    img.header.set_xyzt_units("mm")
    if label:
        img.header.set_intent("label")
    tmp = path.with_name(f".{path.name}.tmp.nii.gz")
    nib.save(img, tmp)
    tmp.replace(path)
    check_nifti(path, a, affine)
    return CM.file_sha256(path)


def check_nifti(path, volume_zyx, affine):
    import nibabel as nib

    img = nib.load(path)
    a = np.asarray(volume_zyx)
    CM.require(img.header.get_xyzt_units()[0] == "mm" and img.shape == a.shape[::-1]
               and img.get_data_dtype() == a.dtype and np.array_equal(np.asarray(img.dataobj).T, a),
               f"{Path(path).name}: NIfTI grid, type, units or values differ")
    for transform, code in (img.get_sform(coded=True), img.get_qform(coded=True)):
        CM.require(code == 2 and np.allclose(transform, affine, rtol=0, atol=2e-5),
                   f"{Path(path).name}: qform/sform differ from the affine")


def write_npz_checked(path, arrays):
    """Save, read back and compare every array (dtype, shape, values)."""
    digest = CM.save_npz(path, arrays)
    back = CM.load_npz(path)
    CM.require(set(back) == set(arrays), f"{Path(path).name}: keys differ after read-back")
    for k, v in arrays.items():
        v = np.asarray(v)
        CM.require(back[k].dtype == v.dtype and back[k].shape == v.shape and np.array_equal(back[k], v),
                   f"{Path(path).name}: {k} differs after read-back")
    return digest
