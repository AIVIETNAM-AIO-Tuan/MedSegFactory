"""Portable, explicit EXP001 source bindings for the support/ROI pilot.

Export mode uses saved support arrays, never normalized-image zeros. Original
mode is explicit and never substituted for a missing export. Patient aliases
are derived from the entire frozen accepted TRAIN role, not available files.
"""

import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from .brain_support_roi import derive_brain_support

ARRAYS = {"pre_image", "pre_label", "pre_foreground", "post_image", "label",
          "post_foreground", "post_support", "frame_affine"}


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _inside(root, relative):
    text = str(relative).replace("\\", "/")
    parts = PurePosixPath(text)
    if not text or parts.is_absolute() or ".." in parts.parts or ":" in text:
        raise ValueError("Expected a safe explicitly relative source path")
    root = Path(root).resolve()
    result = root.joinpath(*parts.parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Source path escapes its declared root")
    return result


def resolve_original_path(path, dataset_root, *, original_path_prefix="data/RHUH-GBM/",
                          nifti_root=None, nifti_path_prefix=None):
    """Remove exact repo/dataset prefixes; never search or guess moved files."""
    text = str(path).replace("\\", "/")
    prefix = str(original_path_prefix).replace("\\", "/")
    if not prefix.endswith("/") or not text.startswith(prefix):
        raise ValueError("Original source does not match the exact declared path prefix")
    relative = text[len(prefix):]
    if nifti_root is not None:
        if not nifti_path_prefix:
            raise ValueError("nifti_root override requires an explicit nifti_path_prefix")
        prefix = str(nifti_path_prefix).replace("\\", "/")
        if not prefix.endswith("/") or not relative.startswith(prefix):
            raise ValueError("Original source does not match the declared NIfTI subtree prefix")
        relative = relative[len(prefix):]
    return _inside(dataset_root if nifti_root is None else nifti_root, relative)


def _affine(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or abs(np.linalg.det(matrix[:3, :3])) < 1e-8):
        raise ValueError("Invalid source/frame affine")
    return matrix


def _newline_hashes(path):
    text = Path(path).read_text(encoding="utf-8")
    return {file_sha256(path), hashlib.sha256(text.encode()).hexdigest(),
            hashlib.sha256(text.replace("\n", "\r\n").encode()).hexdigest()}


def _checked_hash(path, expected):
    value = file_sha256(path)
    if value != expected:
        raise ValueError("Source hash differs: " + Path(path).name)
    return value


def _export_sidecar(path, patient, entry, split_hashes):
    sidecar = _json(path)
    if sidecar.get("patient") != patient or sidecar.get("role") != "train":
        raise ValueError("Export patient/TRAIN role binding differs")
    if sidecar.get("split_sha256") not in split_hashes:
        raise ValueError("Export split binding differs")
    for visit in ("pre", "post"):
        for name in ("t1ce", "label"):
            if sidecar["source_hashes"][visit][name] != entry[visit][name]["file_sha256"]:
                raise ValueError("Export original-source binding differs")
    registration = sidecar["registration"]
    if registration.get("direction") != "pre_point_to_post_point":
        raise ValueError("Unknown registration direction; expected PRE-RAS to POST-RAS pull")
    pull = _affine(registration["matrix_ras"])
    inverse = _affine(registration["inverse_matrix_ras"])
    if not np.allclose(pull @ inverse, np.eye(4), rtol=0, atol=1e-5):
        raise ValueError("Recorded pair pull/inverse differ")
    frame = sidecar["frame"]
    shape = frame["shape_xyz"]
    if len(shape) != 3 or any(not isinstance(n, int) or n < 2 for n in shape):
        raise ValueError("Invalid export frame shape")
    _affine(frame["affine_ras"])
    return sidecar


def _original_geometry_link(entry):
    for visit in ("pre", "post"):
        image, label = entry[visit]["t1ce"], entry[visit]["label"]
        if (label["unit"] != "mm" or image["unit"] not in ("mm", "unknown")
                or image["shape"] != label["shape"]
                or not np.allclose(_affine(image["affine"]), _affine(label["affine"]), rtol=0, atol=1e-5)):
            raise ValueError("Manifest original MRI/pathology millimetre geometry link differs")


def _export_headers(path, frame):
    """Inspect tiny NPY headers; arrays are read only in load_case_sources."""
    headers = {}
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(ARRAYS) or set(names) != {key+".npy" for key in ARRAYS}:
            raise ValueError("Unexpected or duplicate export arrays")
        for name in names:
            with archive.open(name) as stream:
                version = np.lib.format.read_magic(stream)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                if reader is None:
                    raise ValueError("Unsupported NPY header version")
                shape, _, dtype = reader(stream)
            key = name[:-4]
            expected_shape = (4, 4) if key == "frame_affine" else tuple(frame["shape_xyz"][::-1])
            expected_dtype = np.float64 if key == "frame_affine" else (
                np.float32 if key.endswith("image") else np.uint8 if key in ("label", "pre_label") else np.bool_)
            if shape != expected_shape or dtype != np.dtype(expected_dtype):
                raise ValueError("Export array shape/dtype differs: " + key)
            headers[key] = {"shape": list(shape), "dtype": dtype.str}
    return headers


def preflight_sources(dataset_root, config, *, source_mode="export", nifti_root=None, nifti_path_prefix=None):
    """Bind selected cases to all accepted TRAIN aliases and exact source bytes.

    Config source_fingerprints={manifest,split,policy} contains canonical JSON
    SHA256 values. config=None permits unfrozen synthetic fixtures only.
    Missing/invalid case sources are explicit; metadata/role failures raise.
    """
    if source_mode not in ("export", "original"):
        raise ValueError("source_mode must explicitly be export or original")
    cfg = {} if config is None else (_json(config) if isinstance(config, (str, Path)) else dict(config))
    root = Path(dataset_root).resolve()
    experiment = _inside(root, cfg.get("source_experiment_subdir", "synthesis/EXP-2026-001"))
    locations = {"manifest": experiment / "manifest/case_manifest.json", "split": experiment / "split/split.json",
                 "policy": experiment / "registration_policy/acceptance_policy_v1.json"}
    objects, metadata = {}, {}
    expected = cfg.get("source_fingerprints", {})
    if config is not None and set(expected) != set(locations):
        raise ValueError("Config must freeze manifest/split/policy source_fingerprints")
    for name, path in locations.items():
        value = _json(path)
        fingerprint = canonical_sha256(value)
        if config is not None and fingerprint != expected[name]:
            raise ValueError("Frozen canonical source fingerprint differs: " + name)
        objects[name] = value
        metadata[name] = {"path": str(path), "raw_sha256": file_sha256(path), "canonical_sha256": fingerprint,
                          "normalized_lf_sha256": hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()}
    split, policy, manifest = (objects[name] for name in ("split", "policy", "manifest"))
    roles = {name: set(row["patients"]) for name, row in split["roles"].items()}
    if any(roles[a] & roles[b] for a in roles for b in roles if a < b):
        raise ValueError("Patient leakage across frozen roles")
    train = split["roles"]["train"]["patients"]
    excluded = policy["excluded_training"]
    if len(set(train)) != len(train) or not set(excluded).issubset(train):
        raise ValueError("Invalid TRAIN membership or excluded-training policy")
    accepted = sorted(set(train)-set(excluded))
    if len(accepted) != cfg.get("expected_accepted_train_count", 24) or not set(accepted).issubset(manifest["patients"]):
        raise ValueError("Full accepted TRAIN cohort differs")
    aliases = {f"T{i:02d}": patient for i, patient in enumerate(accepted, 1)}
    requested = list(cfg.get("cases", aliases))
    if len(set(requested)) != len(requested) or not set(requested).issubset(aliases):
        raise ValueError("Requested aliases are outside frozen accepted TRAIN")
    split_hashes = _newline_hashes(locations["split"])
    if "manifest_sha256" in split and split["manifest_sha256"] not in _newline_hashes(locations["manifest"]):
        raise ValueError("Split manifest binding differs")
    cases = {}
    for alias in requested:
        patient = aliases[alias]
        entry = manifest["patients"][patient]
        case = {"patient": patient, "source_mode": source_mode, "status": "READY", "paths": {}, "hashes": {},
                "source_geometry": {v: {k: entry[v]["t1ce"][k] for k in ("shape", "affine", "unit")}
                                    for v in ("pre", "post")},
                "backgrounds": {v: entry[v]["t1ce"]["background"] for v in ("pre", "post")}}
        try:
            if entry.get("patient") != patient or str(entry["pre"]["visit"]) != "0" or str(entry["post"]["visit"]) != "1":
                raise ValueError("Original patient/PRE0/POST1 binding differs")
            _original_geometry_link(entry)
            sidecar_path = experiment / "export_v1/train" / (patient+".json")
            if source_mode == "export":
                sidecar = _export_sidecar(sidecar_path, patient, entry, split_hashes)
                case.update(sidecar=sidecar)
                case["paths"]["sidecar"] = str(sidecar_path)
                case["hashes"]["sidecar"] = file_sha256(sidecar_path)
                case["pair_sidecar_status"] = "AVAILABLE"
            elif sidecar_path.exists():
                try:
                    case["sidecar"] = _export_sidecar(sidecar_path, patient, entry, split_hashes)
                    case["paths"]["sidecar"] = str(sidecar_path)
                    case["hashes"]["sidecar"] = file_sha256(sidecar_path)
                    case["pair_sidecar_status"] = "AVAILABLE"
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    case["pair_sidecar_status"] = "INVALID"
                    case["pair_sidecar_reason"] = type(exc).__name__+": "+str(exc)
            else:
                case["pair_sidecar_status"] = "UNAVAILABLE"
            if source_mode == "export":
                path = sidecar_path.with_suffix(".npz")
                case["hashes"]["npz"] = _checked_hash(path, case["sidecar"]["npz_sha256"])
                case["paths"]["npz"] = str(path)
                case["array_headers"] = _export_headers(path, case["sidecar"]["frame"])
            else:
                for visit in ("pre", "post"):
                    case["paths"][visit], case["hashes"][visit] = {}, {}
                    for name in ("t1ce", "label"):
                        row = entry[visit][name]
                        path = resolve_original_path(row["path"], root,
                            original_path_prefix=cfg.get("original_path_prefix", "data/RHUH-GBM/"), nifti_root=nifti_root,
                            nifti_path_prefix=nifti_path_prefix or cfg.get("nifti_path_prefix"))
                        key = "image" if name == "t1ce" else "label"
                        case["paths"][visit][key] = str(path)
                        case["hashes"][visit][key] = _checked_hash(path, row["file_sha256"])
        except FileNotFoundError as exc:
            case.update(status="MISSING_SOURCE", reason=str(exc))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            case.update(status="INVALID_SOURCE", reason=type(exc).__name__+": "+str(exc))
        cases[alias] = case
    return {"status": "PREFLIGHT_COMPLETE" if all(c["status"] == "READY" for c in cases.values()) else "PREFLIGHT_PARTIAL",
            "source_mode": source_mode, "dataset_root": str(root), "aliases": aliases, "requested_cases": requested,
            "metadata": metadata, "cases": cases,
            "interpretation": "Explicit TRAIN source bindings; POST content is retrospective QC, not a PRE inference condition"}


def _labels(values):
    array = np.asarray(values)
    if array.ndim != 3 or not np.isfinite(array).all() or not np.isin(array, (0, 1, 2, 3)).all():
        raise ValueError("Invalid hard pathology IDs0/1/2/3")
    return array


def _header_fov(shape, affine, frame_shape, frame_affine):
    mapping = np.linalg.inv(_affine(affine)) @ _affine(frame_affine)
    grid = np.ogrid[tuple(slice(0, n) for n in frame_shape)]
    result = np.ones(frame_shape, bool)
    for axis in range(3):
        coordinate = sum(mapping[axis, j]*grid[j] for j in range(3))+mapping[axis, 3]
        result &= (coordinate >= -1e-6) & (coordinate <= shape[axis]-1+1e-6)
    return result


def load_case_sources(preflight_record, alias):
    """Load one explicitly bound case. Full array reads belong on user Colab."""
    record = preflight_record
    if alias not in record["cases"] or record["cases"][alias]["status"] != "READY":
        raise ValueError("Requested case has no READY source binding")
    case = record["cases"][alias]
    if case["patient"] != record["aliases"].get(alias) or case["source_mode"] != record["source_mode"]:
        raise ValueError("Case alias/source mode binding differs")
    for row in record["metadata"].values(): _checked_hash(row["path"], row["raw_sha256"])
    visits = {}
    if "sidecar" in case["paths"]: _checked_hash(case["paths"]["sidecar"], case["hashes"]["sidecar"])
    if record["source_mode"] == "export":
        _checked_hash(case["paths"]["npz"], case["hashes"]["npz"])
        with np.load(case["paths"]["npz"], allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in ARRAYS}
        frame = case["sidecar"]["frame"]
        affine = _affine(frame["affine_ras"])
        if not np.allclose(arrays["frame_affine"], affine, rtol=0, atol=1e-6):
            raise ValueError("NPZ affine differs from recorded PRE frame")
        for visit, image_key, label_key, support_key in (("pre", "pre_image", "pre_label", "pre_foreground"),
                                                        ("post", "post_image", "label", "post_foreground")):
            values = arrays[image_key].transpose(2, 1, 0)
            label = _labels(arrays[label_key]).transpose(2, 1, 0)
            support = arrays[support_key].transpose(2, 1, 0).copy()
            if values.shape != tuple(frame["shape_xyz"]) or not np.isfinite(values).all() or values.min() < -1e-6 or values.max() > 1+1e-6:
                raise ValueError("Invalid normalized export image/frame")
            image = nib.Nifti1Image(values, affine)
            image.set_qform(affine, 2)
            image.set_sform(affine, 2)
            image.header.set_xyzt_units("mm")
            geometry = case["source_geometry"]["pre"]
            fov = (arrays["post_support"].transpose(2, 1, 0).copy() if visit == "post" else
                   _header_fov(geometry["shape"], geometry["affine"], values.shape, affine))
            visits[visit] = {"image": image, "label": label, "supplied_support": support, "fov": fov,
                             "background": None, "support_provenance": "EXPORTED_"+support_key.upper(),
                             "spatial_frame": "RECORDED_PRE_FRAME", "unit_link": "EXPORTED_MM_FRAME"}
        pull, aligned = np.eye(4), True
    else:
        for visit in ("pre", "post"):
            paths = case["paths"][visit]
            for name in ("image", "label"): _checked_hash(paths[name], case["hashes"][visit][name])
            image, label_image = nib.load(paths["image"]), nib.load(paths["label"])
            if image.shape != label_image.shape or not np.allclose(image.affine, label_image.affine, rtol=0, atol=1e-5):
                raise ValueError("Original MRI/pathology geometry differs")
            if label_image.header.get_xyzt_units()[0] != "mm" or image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
                raise ValueError("Original MRI/label millimetre unit link is unavailable")
            values, label = image.get_fdata(dtype=np.float32), _labels(np.asarray(label_image.dataobj))
            geometry = case["source_geometry"][visit]
            if image.shape != tuple(geometry["shape"]) or not np.allclose(image.affine, geometry["affine"], rtol=0, atol=1e-5):
                raise ValueError("Original MRI differs from manifest geometry")
            derive_brain_support(values, image.affine, recorded_background=case["backgrounds"][visit])
            visits[visit] = {"image": image, "label": label, "supplied_support": None,
                             "fov": np.ones(image.shape, bool), "background": case["backgrounds"][visit],
                             "support_provenance": "RECORDED_BACKGROUND_SUPPORT_PROXY",
                             "spatial_frame": "ORIGINAL_"+visit.upper(), "unit_link": "SAME_GRID_ORIGINAL_PATHOLOGY_MM"}
        sidecar = case.get("sidecar")
        pull = None if sidecar is None else _affine(sidecar["registration"]["matrix_ras"])
        aligned = False
    return {"case": alias, "patient": case["patient"], "source_mode": record["source_mode"], "visits": visits,
            "pair_already_aligned": aligned, "pair_pull_ras": pull,
            "pair_sidecar_status": case.get("pair_sidecar_status", "UNAVAILABLE"),
            "pair_pull_direction": "CURRENT_PRE_FRAME_TO_CURRENT_POST_SOURCE_RAS" if pull is not None else "UNAVAILABLE",
            "original_pair_pull_ras": None if "sidecar" not in case else case["sidecar"]["registration"]["matrix_ras"]}
