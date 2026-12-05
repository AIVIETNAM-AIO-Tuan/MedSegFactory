"""TRAIN-only cache for the frozen TEXT3D main GPU recipe.

Real registered POST MRI and the unchanged K1 weak mask teacher supervise both
arms. Observed primary POST-bed points supply TRAIN-only SDF conditions; these
points are not tissue-motion truth or a PRE-only patient prior. Missing points
produce an explicit zero-channel sentinel, never an invented zero displacement.
There is no cavity-containment or VAE reconstruction gate in this recipe.
"""
import hashlib
import io
import json
import re
import stat
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

CONFIG = "configs/experiments/EXP-2026-014-A1-TEXT3D-GPU.json"
BUNDLE_VERSION = "text3d-gpu-private-v1"
TEACHER = "real_POST_MRI_plus_unchanged_legacy_K1_weak_p_NOT_full_cavity_GT"
_ALIAS = re.compile(r"T[0-9]{2}\Z")


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


def _array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.dtype.str, value.shape)).encode() + value.tobytes()).hexdigest()


def _hash(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 digest")
    return value


def _member(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or any(ord(char) < 32 for char in name)):
        raise ValueError("Invalid private ZIP member name")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError("Private ZIP members must be canonical relative paths")
    return name


def load_gpu_config(repo_root=None, config_path=None):
    """Read the approved 500-update main recipe; reject silent recipe drift."""
    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    path = Path(config_path or CONFIG)
    if not path.is_absolute():
        path = repo / path
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    t, g, model = cfg["training"], cfg["geometry"], cfg["model"]
    if (cfg.get("version") != "text3d-main-gpu-v1"
            or cfg.get("scope") != "MAIN_TRAIN_AND_GENERATE_NO_SEPARATE_OVERFIT"
            or cfg["dataset"]["expected_train"] != 24
            or t["arms"] != ["H11", "H12"] or t["steps"] != 500
            or t["checkpoint_steps"] != [250, 500] or t["separate_overfit_steps"] != 0
            or t["missing_spatial"] != "all_zero_channel_not_zero_displacement"
            or t["microbatch"] * t["accumulation"] != t["effective_batch"]
            or t["effective_batch"] != 20 or g["q"] != 1 or g["margin_mm"] != 5
            or g["sdf_clip_mm"] != 10 or g["crop_mm"] != 192 or g["out_px"] != 512
            or g["cell"] != 8 or model["mask_codec"] != "class_separated_rgb"
            or model["h11_channels"] != 11 or model["h12_channels"] != 12):
        raise ValueError("Use the frozen TEXT3D main GPU recipe")
    return cfg


@dataclass
class Bundle:
    """Validated private ZIP; arrays are read without extracting any member."""
    metadata: dict
    anchors: dict
    sha256: str
    path: Path
    _manifest: dict = field(repr=False)

    def p(self, alias):
        """Return the original hash-bound finite floating weak p array."""
        entry = self.metadata["references"][alias]
        with zipfile.ZipFile(self.path) as archive:
            raw = archive.read(entry["file"])
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["file_sha256"] or digest != self._manifest[entry["file"]]:
            raise ValueError(f"{alias}: private reference file hash differs")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            p = archive["p"].copy()
        if (p.ndim != 3 or any(size < 1 for size in p.shape) or p.dtype.kind != "f"
                or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
            raise ValueError(f"{alias}: weak p must be finite floating [Z,Y,X] in [0,1]")
        if _array_sha(p) != entry["array_sha256"]:
            raise ValueError(f"{alias}: private reference array hash differs")
        return p


def load_bundle(zip_path):
    """Verify every ZIP payload, source/reference roster and source-bound anchor."""
    path = Path(zip_path).resolve()
    digest = _digest(path)
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len({entry.filename for entry in entries}) != len(entries):
            raise ValueError("Duplicate private ZIP member")
        files = {}
        for entry in entries:
            if entry.is_dir():
                _member(entry.filename.rstrip("/"))
                continue
            _member(entry.filename)
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("Symlinks are not private bundle payloads")
            files[entry.filename] = entry
        if "files_sha256.json" not in files:
            raise ValueError("Private ZIP has no SHA256 manifest")
        manifest = json.loads(archive.read("files_sha256.json"))
        if not isinstance(manifest, dict) or set(manifest) != set(files) - {"files_sha256.json"}:
            raise ValueError("Private ZIP manifest must bind every payload exactly")
        for name, expected in manifest.items():
            _member(name)
            if hashlib.sha256(archive.read(name)).hexdigest() != _hash(expected):
                raise ValueError("Private ZIP payload hash differs: " + name)
        metadata = json.loads(archive.read("metadata.json"))
        if metadata.get("version") != BUNDLE_VERSION:
            raise ValueError("Wrong private TEXT3D bundle version")
        for name in ("split_sha256", "policy_sha256"):
            _hash(metadata[name])
        if metadata.get("mask_codec", "class_separated_rgb") != "class_separated_rgb":
            raise ValueError("The private legacy teacher uses class_separated_rgb")
        anchor_name = _member(metadata["anchors_file"])
        anchors = json.loads(archive.read(anchor_name))
        if anchors.get("frame") != "registered_common_RAS_mm":
            raise ValueError("TRAIN anchors must declare registered_common_RAS_mm")
        sources, references = metadata["source_exports"], metadata["references"]
        if (not sources or set(sources) != set(references) or set(sources) != set(anchors["cases"])
                or any(_ALIAS.fullmatch(alias) is None for alias in sources)):
            raise ValueError("Private source, reference and anchor alias rosters differ")
        for alias, source in sources.items():
            source_hash = _hash(source["npz_sha256"])
            ref = references[alias]
            if (_member(ref["file"]) != f"references/{alias}.npz"
                    or _hash(ref["file_sha256"]) != manifest.get(ref["file"])):
                raise ValueError(f"{alias}: reference filename/file binding differs")
            _hash(ref["array_sha256"])
            anchor = anchors["cases"][alias]
            if (anchor.get("source_npz_sha256") != source_hash
                    or "proposed_primary_centre_ras_mm" not in anchor):
                raise ValueError(f"{alias}: missing source-bound frozen primary proposal")
            point = anchor["proposed_primary_centre_ras_mm"]
            if point is not None:
                point = np.asarray(point, float)
                uncertainty = anchor.get("uncertainty_mm")
                if (point.shape != (3,) or not np.isfinite(point).all()
                        or uncertainty is None or not np.isfinite(uncertainty) or uncertainty < 4):
                    raise ValueError(f"{alias}: invalid primary proposal/engineering uncertainty")
    bundle = Bundle(metadata, anchors, digest, path, manifest)
    # Validate arrays now, before any encoder/model work; p() rechecks on access.
    for alias in sorted(sources):
        bundle.p(alias)
    if _digest(path) != digest:
        raise ValueError("Private bundle changed while being read")
    return bundle


def _training_arrays(source, expected_hash):
    actual = _digest(source)
    sidecar = json.loads(source.with_suffix(".json").read_text(encoding="utf-8-sig"))
    if actual != expected_hash or sidecar.get("npz_sha256") != actual:
        raise ValueError("TRAIN source export differs from private bundle or sidecar")
    names = ("pre_image", "post_image", "pre_label", "label", "pre_foreground", "frame_affine")
    with np.load(source, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in names}
    shape = arrays["pre_label"].shape
    if (len(shape) != 3 or any(size < 1 for size in shape)
            or any(arrays[name].shape != shape for name in names[:-1])):
        raise ValueError("TRAIN arrays must share one nonempty [Z,Y,X] frame")
    for name in ("pre_image", "post_image"):
        value = arrays[name]
        if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError(name + " must be finite in [0,1]")
    for name in ("pre_label", "label"):
        if arrays[name].dtype.kind not in "iu" or not np.isin(arrays[name], (0, 1, 2, 3)).all():
            raise ValueError(name + " must contain integer IDs 0..3")
    if (arrays["label"] == 1).any():
        raise ValueError("Legacy weak-cavity teacher requires unused official POST ID1")
    if not np.isin(arrays["pre_foreground"], (0, 1)).all():
        raise ValueError("PRE support must be binary")
    affine = arrays["frame_affine"]
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])
            or not np.allclose(affine[:3, :3].T @ affine[:3, :3], np.eye(3), atol=1e-6)):
        raise ValueError("TRAIN working frame must have orthogonal 1 mm geometry")
    if _digest(source) != actual:
        raise ValueError("TRAIN source changed while loading")
    return arrays, _digest(source.with_suffix(".json"))


def _training_sdf(arrays, anchor, crop, cfg):
    from . import scaffold_conditioning as SC
    from .centroid_geometry import centroid_ras, translate_template

    g = cfg["geometry"]
    shape = arrays["pre_label"].shape
    point = anchor["proposed_primary_centre_ras_mm"]
    if point is None:
        latent = np.zeros((shape[0], 1, g["out_px"] // g["cell"], g["out_px"] // g["cell"]), np.float32)
        return latent, {"spatial_available": False, "status": "MISSING_PRIMARY_POINT_ZERO_SENTINEL",
                        "delta_RAS_mm": None, "primary_RAS_mm": None,
                        "anchor_status": anchor.get("status"), "sdf_sha256": _array_sha(latent)}
    core, support = SC.core_of(arrays), SC.brain_support(arrays)
    if not core.any():
        raise ValueError("A TRAIN primary point requires a nonempty PRE core")
    affine, spacing = np.asarray(arrays["frame_affine"], float), SC.spacing_of(arrays)
    delta = np.asarray(point, float) - np.asarray(centroid_ras(core, affine))
    template, transform = translate_template(core, affine, delta, q=1.)
    pad = int(np.ceil(g["margin_mm"] / min(spacing))) + 2
    padded = np.pad(core, pad)
    padded_affine = affine.copy()
    padded_affine[:3, 3] -= affine[:3, :3] @ np.full(3, pad)
    dilated = SC.dilate_mm(padded, spacing, g["margin_mm"])
    shifted, _ = translate_template(dilated, padded_affine, delta, q=1.)
    raw = shifted[tuple(slice(pad, pad + size) for size in shape)]
    region = raw & support
    sdf = SC.signed_distance(region, spacing, g["sdf_clip_mm"])
    latent = SC.latent_sdf(sdf, crop, slice(0, shape[0]), g["cell"])
    full = int(transform["unclipped_reference_voxels"])
    raw_count, kept_count = int(raw.sum()), int(region.sum())
    outside_crop = int((region & ~crop["covered_yx"][None]).sum())
    return latent, {
        "spatial_available": True, "status": "OBSERVED_PRIMARY_POINT_TRAIN_ONLY",
        "anchor_status": anchor.get("status"),
        "anchor_provisional": anchor.get("status") != "PLACED",
        "primary_RAS_mm": list(map(float, point)), "delta_RAS_mm": delta.tolist(),
        "uncertainty_mm": float(anchor["uncertainty_mm"]),
        "repeat_distance_mm": anchor.get("repeat_distance_mm"),
        "template_full_voxels": full, "template_frame_voxels": int(template.sum()),
        "template_supported_voxels": int((template & support).sum()),
        "template_unavailable_fraction": (full - int((template & support).sum())) / full if full else None,
        "R_raw_voxels": raw_count, "R_supported_voxels": kept_count,
        "R_support_removed_fraction": (raw_count - kept_count) / raw_count if raw_count else None,
        "R_outside_crop_voxels": outside_crop,
        "R_crop_excluded_fraction": outside_crop / kept_count if kept_count else None,
        "sdf_sha256": _array_sha(latent), "scope": "DIAGNOSTIC_FRACTIONS_NO_CONTAINMENT_OR_VAE_GATE"}


def prepare_gpu_cache(dataset_root, bundle_path, vae, encode_text, text_config, cfg, *,
                      repo_root=None, batch=8, say=print):
    """Encode all frozen TRAIN slices and return ``(cache, JSON-safe report)``.

    This function writes no files and never reads a DEV/test source. Missing
    spatial supervision does not remove a patient, slice, image or mask loss.
    """
    import torch

    from . import scaffold_conditioning as SC
    from .cavity_targets import grid_target
    from .scaffold_conditioning_experiment import conditioning_record, conditioning_text
    from .text3d_probe import load_config, training_sources
    from .training import build_feature_cache
    from .working_grid import to_working_grid

    if cfg["model"]["mask_codec"] != "class_separated_rgb":
        raise ValueError("TEXT3D main cache requires the unchanged legacy class-separated codec")
    text_config = cfg.get("text_config", text_config)
    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    cpu_cfg = load_config(repo, repo / cfg["cpu_config"])
    sources = training_sources(dataset_root, cpu_cfg)
    bundle = load_bundle(bundle_path)
    expected = cfg["dataset"]["expected_train"]
    if (len(sources) != expected or set(sources) != set(bundle.metadata["source_exports"])
            or any(bundle.metadata[name + "_sha256"] != cpu_cfg["dataset"][name + "_sha256"]
                   for name in ("split", "policy"))):
        raise ValueError("Private bundle differs from the complete frozen accepted TRAIN roster/split/policy")
    reference = next(vae.parameters())
    records, rows, source_hashes, sidecar_hashes = {}, {}, {}, {}
    for alias, source in sorted(sources.items()):
        expected_hash = bundle.metadata["source_exports"][alias]["npz_sha256"]
        arrays, sidecar_hash = _training_arrays(Path(source), expected_hash)
        p = bundle.p(alias)
        if p.shape != arrays["pre_label"].shape:
            raise ValueError(f"{alias}: weak p and source frame shapes differ")
        if ((p > 0) & (arrays["label"] != 0)).any():
            raise ValueError(f"{alias}: legacy weak p overlaps an official POST label")
        crop, grid = to_working_grid(arrays, crop_mm=cfg["geometry"]["crop_mm"],
                                     out_px=cfg["geometry"]["out_px"])
        grid["cavity_soft"] = grid_target(p, crop, grid["label"])
        one = build_feature_cache({alias: grid}, vae, encode_text, text_config, batch=batch,
                                  device=reference.device, mask_codec=cfg["model"]["mask_codec"])
        latent, spatial = _training_sdf(arrays, bundle.anchors["cases"][alias], crop, cfg)
        flag = SC.train_flag(arrays["label"])
        cavity_pixels = (grid["cavity_soft"] >= .5).sum(axis=(1, 2))
        ret_pixels = (grid["label"] == SC.RET_ID).sum(axis=(1, 2))
        record = conditioning_record(one["patients"][alias], flag=flag, sdf=latent,
                                     cavity_pixels=cavity_pixels, ret_pixels=ret_pixels)
        for name in ("z_pre", "m_pre", "image_mean", "image_logvar", "mask_mean", "mask_logvar", "sdf"):
            if not bool(torch.isfinite(record[name]).all()):
                raise ValueError(f"{alias}: non-finite encoded cache field {name}")
        record.update(cohort="RHUH", spatial_provenance=spatial, mask_teacher=TEACHER)
        records[alias] = record
        rows[alias] = {
            **spatial, "slices": len(record["prompts"]), "ret_flag": flag,
            "source_npz_sha256": expected_hash, "source_sidecar_sha256": sidecar_hash,
            "p_array_sha256": bundle.metadata["references"][alias]["array_sha256"],
            "p_file_sha256": bundle.metadata["references"][alias]["file_sha256"],
            "weak_C_ref_voxels": int((p >= .5).sum()),
            "crop_excluded_foreground_voxels": int(grid["excluded_foreground_voxels"]),
            "crop_excluded_official_label_voxels": int(grid["excluded_label_voxels"]),
            "all_Z_slices_eligible": True, "teacher_scope": TEACHER}
        source_hashes[alias] = {"npz_sha256": expected_hash}
        sidecar_hashes[alias] = sidecar_hash
        say(f"TEXT3D cache {alias}: {len(record['prompts'])} slices; "
            f"{spatial['status']}; legacy weak teacher, no containment gate")
    text = conditioning_text(encode_text)
    if any(not bool(torch.isfinite(value).all()) for value in text.values()):
        raise ValueError("Non-finite canonical text embeddings")
    lineage = {"version": "text3d-main-cache-v1", "bundle_sha256": bundle.sha256,
               "config_sha256": _json_sha(cfg), "split_sha256": bundle.metadata["split_sha256"],
               "policy_sha256": bundle.metadata["policy_sha256"], "sources": source_hashes,
               "sidecars": sidecar_hashes, "mask_codec": cfg["model"]["mask_codec"],
               "teacher_scope": TEACHER, "condition_source": "frozen_primary_POST_bed_point_TRAIN_only_else_zero_missing_sentinel",
               "conditions": {alias: rows[alias] for alias in sorted(rows)},
               "canonical_text_sha256": {key: _array_sha(value.numpy()) for key, value in text.items()}}
    lineage_sha = _json_sha(lineage)
    cache = {key: one[key] for key in ("format", "scaling_factor", "mask_codec", "mask_codec_max_id")}
    cache.update(arm="TEXT3D_MAIN_LEGACY_WEAK_TEACHER", patients=records, text=text,
                 lineage=lineage, lineage_sha256=lineage_sha, teacher_scope=TEACHER)
    available = sum(row["spatial_available"] for row in rows.values())
    if (_digest(bundle.path) != bundle.sha256
            or any(_digest(Path(path)) != source_hashes[alias]["npz_sha256"]
                   for alias, path in sources.items())):
        raise ValueError("Private bundle or source changed while preparing cache")
    report = {"version": "text3d-main-cache-v1", "status": "PREPARED_NOT_TRAINED",
              "patient_count": len(records), "spatial_available_count": available,
              "spatial_missing_count": len(rows) - available,
              "expected_historical_primary_counts": {"available": 19, "missing": 5},
              "primary_count_matches_historical": available == 19 and len(rows) - available == 5,
              "cases": rows, "source_exports": source_hashes,
              "private_source_paths": {alias: str(path) for alias, path in sources.items()},
              "bundle_sha256": bundle.sha256, "lineage_sha256": lineage_sha,
              "teacher_scope": TEACHER, "all_patients_and_Z_slices_retained": True,
              "containment_gate": "NOT_APPLIED", "VAE_reconstruction_gate": "NOT_APPLIED",
              "clinical_validation": False}
    return cache, report
