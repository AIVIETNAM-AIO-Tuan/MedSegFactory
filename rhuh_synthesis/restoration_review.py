"""Blinded review exports and fixed-window figures for the RAM 2 pilot."""

import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from .manifest import canonical_json, write_once_json
from .scaffold_conditioning_io import digest

METHODS = ("observed", "classical", "restored")
SCORES = ("sharpness", "anatomy", "ret_preservation", "z_artifacts", "new_enhancement")
FIELDS = ("reader_id", "blind_id", *SCORES, "veto", "reason")


def _hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("A review artifact must be inside the run directory")
    return path


def _write_text(path, text):
    path = Path(path)
    encoded = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"{path.name}: completed review artifact differs")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded)
    return digest(path)


def _copy(source, target):
    expected = digest(source)
    target = Path(target)
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"{target.name}: completed review image differs")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if digest(target) != expected:
        raise ValueError(f"{target.name}: review copy failed verification")
    return expected


def _load(root, record, names):
    paths, volumes, geometry = {}, {}, None
    for name in names:
        relative = record["volumes"][name]
        path = _path(root, relative)
        if digest(path) != record["files"][path.name]:
            raise ValueError(f"{record['case']}/{name}: source hash differs")
        image = nib.load(path)
        current = (image.shape, image.affine)
        if geometry is None:
            geometry = current
        elif current[0] != geometry[0] or not np.allclose(current[1], geometry[1], atol=1e-5):
            raise ValueError("Review volumes must share shape and affine")
        image = nib.as_closest_canonical(image)
        values = np.transpose(np.asanyarray(image.dataobj), (2, 1, 0))
        if not np.isfinite(values).all():
            raise ValueError("Review volumes contain nonfinite values")
        paths[name], volumes[name] = path, values
    return paths, volumes


def _plot(root, record, known):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = (("reference",) if known else ()) + METHODS
    paths, volumes = _load(root, record, (*names, "brain", "label"))
    spacing_zyx = np.asarray(nib.as_closest_canonical(nib.load(paths["brain"])).header.get_zooms()[:3])[::-1]
    source_identity = {name: digest(path) for name, path in paths.items()}
    suffix = f"{record['case']}_sigma{float(record['sigma_mm']):g}"
    folder = Path(root) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{suffix}_comparison.png"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous["sources"] != source_identity or digest(path) != previous["figure_sha256"]:
            raise ValueError("Completed comparison figure differs from its sources")
        return path.relative_to(root).as_posix()
    brain = volumes["brain"].astype(bool)
    coords = np.argwhere(brain)
    if not len(coords):
        raise ValueError("Comparison figure needs nonempty source brain support")
    low = np.maximum(coords.min(axis=0) - 3, 0)
    high = np.minimum(coords.max(axis=0) + 4, brain.shape)
    bounds = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    focus = np.argwhere(volumes["label"] == 3)
    if not len(focus):
        focus = np.argwhere(volumes["label"] > 0)
    if not len(focus):
        focus = coords
    centre = np.rint(focus.mean(axis=0)).astype(int)
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 2.9 * len(names)), squeeze=False)
    titles = {"reference": "Clean reference", "observed": "Observed", "classical": "Classical Tikhonov",
              "restored": "RAM 2"}
    for row, name in enumerate(names):
        volume = volumes[name]
        planes = (volume[centre[0], bounds[1], bounds[2]][:, ::-1],
                  volume[bounds[0], centre[1], bounds[2]][:, ::-1],
                  volume[bounds[0], bounds[1], centre[2]])
        for axis, plane in enumerate(planes):
            ax = axes[row, axis]
            aspect = (spacing_zyx[1] / spacing_zyx[2], spacing_zyx[0] / spacing_zyx[2],
                      spacing_zyx[0] / spacing_zyx[1])[axis]
            ax.imshow(plane, origin="lower", cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest", aspect=aspect)
            ax.set_title(f"{titles[name]} | {('axial', 'coronal', 'sagittal')[axis]} index {centre[axis]}", fontsize=9)
            ax.axis("off")
    fig.suptitle(f"{record['case']} | sigma {float(record['sigma_mm']):g} mm | researcher comparison")
    fig.text(.5, .015, "Same source-selected planes and window [0, 1]. R is screen-left in axial/coronal. "
             + ("Reference is the source MRI before synthetic degradation." if known else
                "Observed is the real MRI. A clean same-time reference is unavailable."), ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .035, 1, .97))
    partial = path.with_name(path.stem + ".partial.png")
    fig.savefig(partial, dpi=140)
    plt.close(fig)
    if path.exists():
        if digest(path) != digest(partial):
            raise FileExistsError("An unconfirmed comparison figure differs")
        partial.unlink()
    else:
        partial.replace(path)
    write_once_json(receipt, {"sources": source_identity, "figure_sha256": digest(path),
                              "centre_zyx": centre.tolist(), "spacing_zyx_mm": spacing_zyx.tolist(),
                              "window": [0, 1]})
    return path.relative_to(root).as_posix()


def export_known_grids(root, records, cfg):
    """Researcher figures with a clean reference, fixed planes and fixed intensity window."""
    return [_plot(Path(root), record, True) for record in records]


def export_review(root, records, cfg):
    """Export opaque-image review packages and keep the allocation key private."""
    root = Path(root)
    seed = cfg.get("review", {}).get("seed", cfg.get("gate", {}).get("bootstrap_seed", 20261204))
    entries, loaded = {}, {}
    for record in records:
        paths, _ = _load(root, record, (*METHODS, "label", "brain"))
        key = (record["case"], float(record["sigma_mm"]))
        if key in loaded:
            raise ValueError("Duplicate case and sigma in review export")
        loaded[key] = paths
        for method in METHODS:
            token = f"{seed}|{key[0]}|{key[1]:g}|{method}"
            blind_id = "R" + hashlib.sha256(token.encode()).hexdigest()[:12].upper()
            if blind_id in entries:
                raise ValueError("Blinded ID collision")
            entries[blind_id] = {"case": key[0], "sigma_mm": key[1], "method": method,
                                 "source": record["volumes"][method], "source_sha256": digest(paths[method])}
    if not entries:
        raise ValueError("Review export needs completed target outputs")
    identity = {"config_sha256": _hash(cfg), "seed": seed, "entries": entries}
    key_path = root / "review/map.json"
    if key_path.exists():
        previous = json.loads(key_path.read_text(encoding="utf-8"))
        if previous["input_sha256"] != _hash(identity):
            raise ValueError("Review allocation differs from the completed package")
    package = root / "review/package"
    files = {}
    for blind_id, item in sorted(entries.items()):
        paths = loaded[(item["case"], item["sigma_mm"])]
        destinations = {"image": package / "images" / f"{blind_id}.nii.gz",
                        "label": package / "annotations_after_image" / f"{blind_id}_label.nii.gz",
                        "brain": package / "annotations_after_image" / f"{blind_id}_brain.nii.gz"}
        for kind, destination in destinations.items():
            source = paths[item["method"]] if kind == "image" else paths[kind]
            files[destination.relative_to(root).as_posix()] = _copy(source, destination)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for blind_id in sorted(entries):
        writer.writerow({"blind_id": blind_id})
    templates = []
    for index in (1, 2):
        path = package / f"reader_{index}.csv"
        files[path.relative_to(root).as_posix()] = _write_text(path, buffer.getvalue())
        templates.append(path.relative_to(root).as_posix())
    instructions = """# Blinded postoperative MRI review

Read each image in axial, coronal and sagittal views before opening its files in annotations_after_image.
Use the opaque image ID in the CSV. Complete one form independently and enter your reader_id.
Copy your blank reader CSV outside this immutable package before filling it. Return the filled copy; keep the package templates unchanged.
All scores run from 0 (severe problem), 1 (major problem), 2 (usable with minor problems) to 3 (clear and consistent with available evidence).
For z_artifacts and new_enhancement, higher scores indicate fewer concerning artifacts or unsupported enhancement changes.
Use U for uncertain and explain it in reason. Veto is yes or no. A yes veto requires a reason and location.
The same-time clean reference is unavailable. This package supports descriptive review of an assumed-physics restoration experiment.
"""
    path = package / "README.md"
    files[path.relative_to(root).as_posix()] = _write_text(path, instructions)
    record = {**identity, "input_sha256": _hash(identity), "files": files,
              "physics_status": "ASSUMED_A", "clinical_decision": "ENGINEERING_ONLY"}
    write_once_json(key_path, record)
    figures = [_plot(root, item, False) for item in records]
    return {"figures": figures, "template": templates, "map": "review/map.json",
            "package": "review/package", "blind_images": len(entries), "review_status": "AWAITING_READERS"}


def import_review(root, csv_paths, cfg):
    """Validate complete independent reader forms and report descriptive review only."""
    root = Path(root)
    path = root / "review/map.json"
    if not path.exists():
        return {"status": "REVIEW_NOT_READY", "reason": "review_package_missing"}
    mapping = json.loads(path.read_text(encoding="utf-8"))
    sidecar = path.with_name(path.name + ".sha256")
    if not sidecar.exists() or _hash(mapping) != sidecar.read_text(encoding="utf-8").split()[0]:
        raise ValueError("Review allocation checksum differs")
    if mapping["config_sha256"] != _hash(cfg):
        raise ValueError("Review config differs")
    for relative, expected in mapping["files"].items():
        if digest(_path(root, relative)) != expected:
            raise ValueError("Completed review package changed")
    expected_ids = set(mapping["entries"])
    readers, inputs, missing = {}, [], []
    for source in csv_paths:
        source = Path(source)
        if not source.is_file():
            missing.append(source.name)
            continue
        checksum = digest(source)
        destination = root / "review/returned" / f"{source.stem}_{checksum[:12]}.csv"
        _copy(source, destination)
        inputs.append({"file": destination.relative_to(root).as_posix(), "sha256": checksum})
        with source.open(encoding="utf-8-sig", newline="") as stream:
            table = csv.DictReader(stream)
            if not set(FIELDS).issubset(table.fieldnames or ()):
                raise ValueError("Review CSV has missing columns")
            for row in table:
                reader, blind_id = row["reader_id"].strip(), row["blind_id"].strip()
                if not reader:
                    continue
                if blind_id not in expected_ids:
                    raise ValueError("Review CSV names an unknown blinded image")
                if blind_id in readers.setdefault(reader, {}):
                    raise ValueError("Duplicate reader/image review")
                scores, incomplete = {}, False
                for field in SCORES:
                    value = row[field].strip().upper()
                    if value in ("U", "UNCERTAIN"):
                        scores[field] = None
                    elif value in ("0", "1", "2", "3"):
                        scores[field] = int(value)
                    elif not value:
                        incomplete = True
                    else:
                        raise ValueError("Review scores must be 0, 1, 2, 3 or U")
                veto = row["veto"].strip().lower()
                reason = row["reason"].strip()
                if not veto:
                    incomplete = True
                elif veto not in ("yes", "no"):
                    raise ValueError("Review veto must be yes or no")
                if (veto == "yes" or any(v is None for v in scores.values())) and not reason:
                    incomplete = True
                readers[reader][blind_id] = {"scores": scores, "veto": veto == "yes", "reason": reason,
                                             "complete": not incomplete}
    completeness = {reader: sum(row["complete"] for row in rows.values()) for reader, rows in readers.items()}
    complete = len(readers) >= 2 and all(count == len(expected_ids) for count in completeness.values()) and not missing
    all_rows = [row for rows in readers.values() for row in rows.values()]
    uncertain = sum(any(value is None for value in row["scores"].values()) for row in all_rows)
    vetoes = sum(row["veto"] for row in all_rows)
    favorable = bool(complete and not uncertain and not vetoes and
                     all(all(value >= 2 for value in row["scores"].values()) for row in all_rows))
    result = {"status": "OK" if complete else "REVIEW_INCOMPLETE", "readers": sorted(readers),
              "expected_images_per_reader": len(expected_ids), "completed_per_reader": completeness,
              "missing_files": missing, "uncertain_rows": uncertain, "veto_rows": vetoes,
              "descriptive_favorable": favorable, "clinical_decision": "ENGINEERING_ONLY_ASSUMED_A",
              "inputs": inputs, "reviews": readers}
    write_once_json(root / "review/imports" / f"{_hash(result)[:16]}.json", result)
    return result
