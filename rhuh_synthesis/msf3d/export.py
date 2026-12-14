"""EXP-2026-029 export of committed samples to NIfTI and three-plane montages (card §6.6, §8.3).

Read-only on the run folder: it opens a downloaded run folder like ``run.rescore`` (identity, plan and every file the
manifest records checked against their SHA-256), takes every COMPLETE sample unit and writes, under a separate output
folder (outside the run folder and outside Git: the files are private derivatives of TRAIN scans):

    <out>/<arm>/<kind>/<name>_image.nii.gz   RAW image, float32, source frame (RAS 1 mm), qform = sform = the frame
    <out>/<arm>/<kind>/<name>_ids.nii.gz     RAW ids, uint8 0-3, the same affine
    <out>/<arm>/<kind>/<name>.json           sidecar: source unit and hashes, frame, h, seeds, model hash, codec,
                                             transform, RAW, synthetic / oracle class, QC and the NIfTI hashes
    <out>/<arm>/<kind>/<name>_montage.png    axial, coronal and sagittal planes through the centre of F (a PRE-only
                                             region, never chosen from the output), one fixed window [0, 1] for all

It never regenerates or edits a sample: the arrays are the committed ones. Each NIfTI is read back and compared with
the array and the affine before its sidecar is written. ``h_flip`` outputs (h contrary to the observed one) go to their
own folder and carry ``h_contrary_to_observed``. A TEXT16 reference sample has no patient frame and is skipped.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import run as R

EXPORT_VERSION = "msf3d-029-export-v1"
WINDOW = (0.0, 1.0)  # the fixed display window of every montage (images are normalized to [0, 1])
ID_COLOURS = {1: (0.20, 0.45, 0.95), 2: (0.98, 0.80, 0.15), 3: (0.90, 0.15, 0.15)}  # cavity, oedema, rET
PLANES = ("axial", "coronal", "sagittal")


class ExportError(RuntimeError):
    """An export that would not match its committed sample (frame, shape, IDs or a NIfTI read-back)."""


def _sha(path):
    return R.file_sha256(path)


def _nifti(path, array_zyx, affine, *, labels):
    """Write one NIfTI (XYZ order, qform = sform = ``affine``, mm) and read it back: data and affine must match."""
    import nibabel as nib

    data = np.asarray(array_zyx, np.uint8 if labels else np.float32)
    image = nib.Nifti1Image(np.ascontiguousarray(data.transpose(2, 1, 0)), np.asarray(affine, float))
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units("mm")
    image.set_data_dtype(np.uint8 if labels else np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.nii.gz")
    nib.save(image, str(partial))
    back = nib.load(str(partial))
    stored = np.asarray(back.dataobj).transpose(2, 1, 0)
    if stored.dtype != data.dtype or not np.array_equal(stored, data):
        raise ExportError(f"{path.name}: the NIfTI read back differs from the committed array")
    for name, (matrix, code) in (("qform", back.get_qform(coded=True)), ("sform", back.get_sform(coded=True))):
        if matrix is None or int(code) != 1 or not np.allclose(matrix, affine, atol=1e-6):
            raise ExportError(f"{path.name}: the {name} differs from the frame affine")
    partial.replace(path)
    return _sha(path)


def centre_of(region):
    """The (Z, Y, X) centre of a region's bounding box (the planes of the montage)."""
    idx = np.argwhere(np.asarray(region, bool))
    if not len(idx):
        raise ExportError("the montage region (F) is empty")
    return [int(v) for v in (idx.min(0) + idx.max(0)) // 2]


def planes_of(array, centre):
    """Axial (Z), coronal (Y) and sagittal (X) planes through ``centre``; each displayed with superior / anterior up."""
    z, y, x = centre
    a = np.asarray(array)
    return {"axial": a[z], "coronal": a[:, y, :], "sagittal": a[:, :, x]}


def montage(path, image, ids, centre, title):
    """Two rows (RAW image; RAW image with the RAW ids) x three planes, window ``WINDOW``; returns the PNG SHA-256."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown, labels = planes_of(image, centre), planes_of(ids, centre)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=100)
    for col, plane in enumerate(PLANES):
        for row in (0, 1):
            ax = axes[row][col]
            ax.imshow(shown[plane], cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1], origin="lower",
                      interpolation="nearest")
            if row == 1:
                overlay = np.zeros((*labels[plane].shape, 4), np.float32)
                for k, colour in ID_COLOURS.items():
                    overlay[labels[plane] == k] = (*colour, 0.55)
                ax.imshow(overlay, origin="lower", interpolation="nearest")
            ax.set_title(f"{plane} {'image' if row == 0 else 'image + ids'}", fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.01, "ids: 1 cavity (blue), 2 oedema (yellow), 3 rET (red); window [0, 1]; planes through the "
                        "centre of F", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.png")
    fig.savefig(partial, format="png")
    plt.close(fig)
    partial.replace(path)
    return _sha(path)


def _classify(body):
    spec = body["spec"]
    oracle = body.get("kind") == "oracle" or spec.get("path") in ("oracle_capacity",)
    record = body.get("record") or {}
    return {"class": "oracle" if oracle or record.get("oracle") else "synthetic",
            "path": spec.get("path"), "kind": spec.get("kind"),
            "h_contrary_to_observed": spec.get("h") == "flipped",  # the plan's h_flip outputs (own folder)
            "note": "synthetic: a scenario-conditioned sample, not an observed outcome; oracle: conditioned on the "
                    "observed TRAIN K_obs / h_obs"}


def export_run(root, *, cfg, pipeline, out_dir, montages=True, say=print):
    """Export every COMPLETE sample of a downloaded run folder (module docstring). Returns a summary."""
    root, out_dir = Path(root).resolve(), Path(out_dir).resolve()
    if out_dir == root or root in out_dir.parents:
        raise ExportError("the export folder must be outside the run folder (the run folder is read-only)")
    identity = R._sidecar_json(root / R.IDENTITY, R.IDENTITY)
    plan = R._sidecar_json(root / R.PLAN, R.PLAN)
    if R.canonical_json(plan) != R.canonical_json(R.build_plan(cfg)) or identity.get(
            "config_sha256") != R.config_sha256(cfg):
        raise R.IntegrityError("export: the config differs from the run's identity or plan")
    manifest = R.strict_json((root / R.MANIFEST).read_text(encoding="utf-8"))
    view = R._FolderState(root, manifest)
    exported, skipped = [], []
    for key, unit in sorted(manifest["units"].items()):
        if not key.startswith("S/") or unit["status"] != "COMPLETE":
            continue
        record_path = R._verified(view, unit["record"], unit["files"][unit["record"]])
        arrays_path = R._verified(view, unit["arrays"], unit["files"][unit["arrays"]])
        body = R.strict_json(record_path.read_text(encoding="utf-8"))
        spec = body["spec"]
        if spec.get("path") == "text_reference":
            skipped.append({"unit": key, "reason": "TEXT16 reference: no patient frame"})
            continue
        with np.load(arrays_path, allow_pickle=False) as data:
            image, ids = data["image"].astype(np.float32), data["ids"]
        ref = pipeline.reference(spec["alias"])
        affine = np.asarray(ref["affine"], float)
        if image.shape != np.shape(ref["pre"]) or ids.shape != image.shape:
            raise ExportError(f"{key}: the sample shape {image.shape} is not the frame of {spec['alias']}")
        frame = R.plain(_check_frame(affine, image.shape))
        if not np.issubdtype(ids.dtype, np.integer) or int(ids.min()) < 0 or int(ids.max()) > 3:
            raise ExportError(f"{key}: ids must be integers 0-3")
        name = spec["key"].split("/")[-1]
        folder = out_dir / spec["arm"] / spec["kind"]
        files = {"image": _nifti(folder / f"{name}_image.nii.gz", image, affine, labels=False),
                 "ids": _nifti(folder / f"{name}_ids.nii.gz", ids, affine, labels=True)}
        centre = centre_of(ref["F"])
        cls = _classify(body)
        if montages:
            title = (f"{cls['class'].upper()} · {spec['arm']} · {spec['kind']} · {spec['alias']} · "
                     f"seeds {spec['seeds']} · RAW")
            files["montage"] = montage(folder / f"{name}_montage.png", image, ids, centre, title)
        rec = body.get("record") or {}
        sidecar = {"export_version": EXPORT_VERSION, "experiment": R.EXPERIMENT, "run_tag": cfg["run_tag"],
                   "unit": key, "source": {"arrays": unit["arrays"], "arrays_sha256": unit["files"][unit["arrays"]],
                                           "record": unit["record"], "record_sha256": unit["files"][unit["record"]]},
                   "alias": spec["alias"], "arm": spec["arm"], "codec": spec.get("codec"), "seeds": spec["seeds"],
                   "h": rec.get("h"), "classification": cls, "output": "RAW",
                   "model_final_sha256": body.get("final_sha256"),
                   "frame": {"space": "source frame (RAS, 1 mm)", "affine": affine.tolist(),
                             "shape_xyz": list(image.shape[::-1]), "check": frame},
                   "transform": "the model-grid pad/crop was inverted in the run (to_source); no resampling here",
                   "montage": {"planes": list(PLANES), "centre_zyx": centre, "window": list(WINDOW),
                               "centre_rule": "bounding-box centre of F (PRE only)"} if montages else None,
                   "qc": {"finite": bool(np.isfinite(image).all()), "ids_present": sorted(int(v) for v in np.unique(ids)),
                          "image_min": float(image.min()), "image_max": float(image.max()),
                          "out_of_range_fraction": rec.get("out_of_range_fraction"),
                          "nifti_read_back": "PASS"},
                   "files_sha256": files}
        R.check_private(json.dumps(sidecar), f"export sidecar {name}")
        side = folder / f"{name}.json"
        R.atomic_write(side, lambda f, s=sidecar: f.write(R.canonical_json(s).encode("utf-8")))
        relative = folder.relative_to(out_dir).as_posix()  # the same summary hash on every OS
        exported.append({"unit": key, "folder": relative, "name": name, **files})
        say(f"export: {key} -> {relative}/{name}")
    summary = {"export_version": EXPORT_VERSION, "run_tag": cfg["run_tag"], "exported": len(exported),
               "skipped": skipped, "items": exported,
               "items_sha256": hashlib.sha256(R.canonical_json(exported).encode("utf-8")).hexdigest()}
    R.atomic_write(out_dir / "export_summary.json", lambda f: f.write(R.canonical_json(summary).encode("utf-8")))
    return summary


def _check_frame(affine, shape_zyx):
    from rhuh_synthesis.k1_pre_scenario import check_frame

    return check_frame(affine, shape_zyx)
