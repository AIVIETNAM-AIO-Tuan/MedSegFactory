"""R2 background files (card EXP044 §5, runtime contract §6): write, read back and verify one exported background.

Per person and model kind (FULL or OOF) four files under ``<kind>/<alias>/``:

  background.npz            B (float32, full PRE grid), U (validity) and F (bool, full grid); B_raw, P, beta (float32)
                            and K0 (bool) inside the U bounding box (crop_start, crop_shape); affine (XYZ -> RAS mm),
                            spacing_mm, axis_order "ZYX", origin_zyx (0, 0, 0: the arrays are the PRE grid) and the
                            provenance JSON.
  background_mri.nii.gz     B, float32, affine in qform and sform (code 2, mm).
  background_valid.nii.gz   U as uint8 (1 = synthesised domain, 0 = PRE copy), same affine.
  record.json               provenance, the SHA-256 of the three files and the output checks (written last).

No POST image, expert label, W or score is ever written here (the R3 hand-off is inference-only). The exclusion zone
around ID3 never changes an output.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..r12 import common as CM
from ..r12 import export as EX

FILES = ("background.npz", "background_mri.nii.gz", "background_valid.nii.gz", "record.json")
NPZ_KEYS = ("B", "U", "F", "crop_start", "crop_shape", "B_raw", "P", "beta", "K0", "affine", "spacing_mm",
            "axis_order", "origin_zyx", "provenance_json")
FORBIDDEN = ("post", "expert", "W", "support", "label", "y_ref", "excl", "loss_mask", "clean_u")


def rels(kind, alias):
    return {name: f"{kind}/{alias}/{name}" for name in FILES}


def u_box(u):
    idx = np.argwhere(np.asarray(u, bool))
    CM.require(len(idx) > 0, "Empty U")
    lo, hi = idx.min(0), idx.max(0) + 1
    return lo.astype(np.int64), (hi - lo).astype(np.int64)


def _box(start, shape):
    return tuple(slice(int(a), int(a) + int(n)) for a, n in zip(start, shape))


def write(folder, x, b_raw, b, clip, provenance):
    """Write the four files of one background, read each back, return the record."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    CM.require(all(k not in provenance for k in FORBIDDEN), "Provenance must not carry POST-derived fields")
    start, shape = u_box(x.U)
    box = _box(start, shape)
    b = np.asarray(b, np.float32)
    CM.require(np.array_equal(b[~x.U], x.pre[~x.U]), f"{x.alias}: B differs from PRE outside U")
    arrays = {"B": b, "U": np.asarray(x.U, bool), "F": np.asarray(x.F, bool), "crop_start": start, "crop_shape": shape,
              "B_raw": np.ascontiguousarray(np.asarray(b_raw, np.float32)[box]),
              "P": np.ascontiguousarray(x.P[box]), "beta": np.ascontiguousarray(x.beta[box]),
              "K0": np.ascontiguousarray(x.K0[box]), "affine": np.asarray(x.affine, np.float64),
              "spacing_mm": np.asarray((1.0, 1.0, 1.0), np.float64), "axis_order": np.asarray("ZYX"),
              "origin_zyx": np.zeros(3, np.int64), "provenance_json": np.asarray(CM.canonical(provenance).decode())}
    files = {"background.npz": EX.write_npz_checked(folder / "background.npz", arrays),
             "background_mri.nii.gz": EX.write_nifti(folder / "background_mri.nii.gz", b, x.affine),
             "background_valid.nii.gz": EX.write_nifti(folder / "background_valid.nii.gz", x.U.astype(np.uint8),
                                                       x.affine, label=True)}
    record = {"provenance": provenance, "files": files, "clip": clip,
              "checks": {"outside_U_changed": int(np.count_nonzero(b[~x.U] != x.pre[~x.U])),
                         "U_voxels": int(x.U.sum()), "crop_start": start.tolist(), "crop_shape": shape.tolist()}}
    CM.write_json(folder / "record.json", record)
    return record


def read(folder, x, expect):
    """(B, B_raw full grid, record, reasons). ``reasons`` lists every check that failed (empty = valid unit)."""
    import nibabel as nib

    folder = Path(folder)
    reasons = []
    try:
        record = CM.read_json(folder / "record.json")
    except (OSError, json.JSONDecodeError) as error:
        return None, None, None, [f"record.json unreadable: {type(error).__name__}"]
    for name in FILES[:3]:
        path = folder / name
        if not path.is_file() or CM.file_sha256(path) != record.get("files", {}).get(name):
            reasons.append(f"{name} missing or differs from its record")
    if reasons:
        return None, None, record, reasons
    z = CM.load_npz(folder / "background.npz")
    if set(z) != set(NPZ_KEYS):
        return None, None, record, [f"NPZ keys differ: {sorted(set(z) ^ set(NPZ_KEYS))}"]
    shape = x.U.shape
    b = z["B"]
    if b.shape != shape or b.dtype != np.float32 or not np.isfinite(b).all():
        return None, None, record, ["B has another grid, type or non-finite values"]
    checks = (("U", np.array_equal(z["U"], x.U)), ("F", np.array_equal(z["F"], x.F)),
              ("affine", np.array_equal(z["affine"], np.asarray(x.affine, np.float64))),
              ("axis_order", str(z["axis_order"].item()) == "ZYX"),
              ("origin", np.array_equal(z["origin_zyx"], np.zeros(3, np.int64))),
              ("spacing", np.array_equal(z["spacing_mm"], np.ones(3))))
    reasons += [f"NPZ {k} differs" for k, ok in checks if not ok]
    try:
        EX.check_nifti(folder / "background_mri.nii.gz", b, x.affine)
        valid = nib.load(folder / "background_valid.nii.gz")
        v = np.asarray(valid.dataobj).T
        if v.dtype != np.uint8 or not np.array_equal(v.astype(bool), x.U) or not np.isin(v, (0, 1)).all():
            reasons.append("validity NIfTI differs from U")
        for transform, code in (valid.get_sform(coded=True), valid.get_qform(coded=True)):
            if code != 2 or not np.allclose(transform, x.affine, rtol=0, atol=2e-5):
                reasons.append("validity NIfTI qform/sform differ")
    except (CM.Blocked, OSError, ValueError) as error:
        reasons.append(f"NIfTI check failed: {error}")
    prov = json.loads(str(z["provenance_json"].item()))
    if prov != record.get("provenance"):
        reasons.append("provenance differs between NPZ and record")
    for key, value in expect.items():
        if prov.get(key) != value:
            reasons.append(f"provenance {key} differs (wrong source, model or fold)")
    if prov.get("kind") == "OOF" and x.alias in prov.get("train", []):
        reasons.append("OOF background of a person the model learned (fold mixing)")
    outside = ~x.U
    changed = int(np.count_nonzero(b[outside] != x.pre[outside]))
    if changed:
        reasons.append(f"B differs from PRE outside U at {changed} voxels")
    start, cshape = z["crop_start"], z["crop_shape"]
    box = _box(start, cshape)
    b_raw = x.P.copy()
    if z["B_raw"].shape != tuple(int(v) for v in cshape) or not np.array_equal(z["P"], x.P[box]) \
            or not np.array_equal(z["beta"], x.beta[box]) or not np.array_equal(z["K0"], x.K0[box]):
        reasons.append("cropped B_raw/P/beta/K0 differ from the inputs")
    else:
        b_raw[box] = z["B_raw"]
        if not np.array_equal(b_raw[~x.U], x.P[~x.U]):
            reasons.append("B_raw differs from P outside U")
        u = x.U
        if not np.array_equal(b[u], np.clip(b_raw[u], 0.0, 1.0)):
            reasons.append("B is not clip(B_raw, 0, 1) inside U")
    return b, b_raw, record, reasons


def manifest(kind, entries, records, tag):
    """Read-only hand-off index of one kind: {alias: model, fold, files with SHA-256 and size}; no POST content."""
    persons = {}
    for alias in sorted(records):
        prov = records[alias]["provenance"]
        CM.require(prov["kind"] == kind and prov["alias"] == alias, f"{alias}: record of another kind or person")
        files = {}
        for name, rel in rels(kind, alias).items():
            CM.require(rel in entries, f"{rel} is not sealed")
            files[name] = {"rel": rel, "sha256": entries[rel]["sha256"], "size": entries[rel]["size"]}
        persons[alias] = {"model": prov["model"], "fold": prov["fold"], "train_sha256": prov["train_sha256"],
                          "weights_sha256": prov["weights_sha256"], "files": files}
    return {"tag": tag, "kind": kind, "read_only": True, "contains_post_or_labels": False, "persons": persons,
            "note": "synthetic MRI backgrounds from PRE-only inputs; not ground truth"}
