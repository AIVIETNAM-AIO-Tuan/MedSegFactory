"""PRE-only geometry for the TEXT3D pilot; no model, POST target or clinical prior.

Arrays are ZYX; the affine maps XYZ voxel centres to registered RAS millimetres.
The existing A1 crop path deliberately requires an orthogonal 1-mm frame.
Conditions retain packed frame masks and a small latent SDF, not nineteen full
float32 frame SDFs. Every declared condition, including invalid ones, enters F.
"""
import hashlib
import json
from dataclasses import dataclass

import numpy as np

from . import scaffold_conditioning as SC
from .centroid_geometry import translate_template
from .representation import make_crop_map

PRE_KEYS = ("pre_image", "pre_label", "pre_foreground", "frame_affine")


def _array_hash(array):
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((value.dtype.str, value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _packed(mask):
    return np.packbits(np.asarray(mask, bool).ravel(), bitorder="little")


def _unpacked(packed, shape):
    return np.unpackbits(packed, count=int(np.prod(shape)), bitorder="little").reshape(shape).astype(bool)


def _config(cfg):
    geometry, rep = dict(cfg.get("geometry", {})), dict(cfg.get("representation", {}))
    margin = float(geometry.get("margin_mm", geometry.get("fixed_margin_mm", 5.)))
    if "margin_mm" in geometry and "fixed_margin_mm" in geometry and margin != float(geometry["fixed_margin_mm"]):
        raise ValueError("Conflicting fixed intervention margins")
    settings = {"margin_mm": margin, "ramp_mm": float(geometry.get("ramp_mm", 10.)),
                "sdf_clip_mm": float(geometry.get("sdf_clip_mm", 10.)),
                "max_clip_fraction": float(geometry.get("max_clip_fraction", .05)),
                "halo_slices": int(geometry.get("halo_slices", 2)),
                "crop_mm": float(rep.get("crop_mm", 192.)), "out_px": int(rep.get("out_px", 512)),
                "cell": int(rep.get("cell", 8)), "level_f": float(cfg.get("source", {}).get("level_f", .5))}
    if (not all(np.isfinite(v) for v in settings.values()) or margin < 0
            or settings["ramp_mm"] <= 0 or settings["sdf_clip_mm"] <= 0
            or not 0 <= settings["max_clip_fraction"] < 1 or settings["halo_slices"] < 0
            or settings["crop_mm"] <= 0 or settings["out_px"] < 1 or settings["cell"] < 1
            or settings["out_px"] % settings["cell"]):
        raise ValueError("Invalid physical geometry or crop settings")
    latent_px = settings["out_px"] // settings["cell"]
    if "latent_px" in rep and int(rep["latent_px"]) != latent_px:
        raise ValueError("latent_px must equal out_px / cell")
    settings["latent_px"] = latent_px
    return settings


def _pre_arrays(arrays):
    # Never enumerate the mapping or inspect an available POST key.
    pre = {key: np.asarray(arrays[key]) for key in PRE_KEYS}
    image, label, support, affine = (pre[key] for key in PRE_KEYS)
    if image.ndim != 3 or not image.size or label.shape != image.shape or support.shape != image.shape:
        raise ValueError("PRE image, label and support must share a nonempty ZYX frame")
    if not np.isfinite(image).all() or not np.isin(label, (0, 1, 2, 3)).all() or not np.isin(support, (0, 1)).all():
        raise ValueError("PRE image must be finite; labels/support must follow their ontology")
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0., 0., 0., 1.], rtol=0, atol=1e-8)):
        raise ValueError("A finite homogeneous XYZ-to-RAS-mm affine is required")
    spacing_xyz = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.allclose(spacing_xyz, 1., rtol=0, atol=1e-6):
        raise ValueError("A1 crop integration requires an orthogonal 1-mm frame; resampling is explicit upstream")
    if not np.allclose(affine[:3, :3].T @ affine[:3, :3], np.eye(3), rtol=0, atol=1e-6):
        raise ValueError("A1 crop integration requires orthogonal affine axes, without shear")
    pre = {"pre_image": image.astype(np.float32, copy=True), "pre_label": label.astype(np.uint8, copy=True),
           "pre_foreground": support.astype(bool, copy=True), "frame_affine": affine.astype(float, copy=True)}
    if not pre["pre_foreground"].any() or not np.isin(pre["pre_label"], (1, 3)).any():
        raise ValueError("Empty PRE support or tumour core")
    return pre, spacing_xyz[::-1]


@dataclass
class ConditionGeometry:
    """One condition: cheap packed masks, reproducible SDF, JSON-safe record."""
    record: dict
    latent_sdf: np.ndarray
    _raw: np.ndarray
    _valid: np.ndarray
    _shape: tuple
    _core: np.ndarray
    _affine: np.ndarray
    _spacing: np.ndarray
    _clip_mm: float

    @property
    def R_raw(self):
        return _unpacked(self._raw, self._shape)

    @property
    def R_valid(self):
        return _unpacked(self._valid, self._shape)

    @property
    def template(self):
        return translate_template(self._core, self._affine, self.record["delta_RAS_mm"], q=1.)[0]

    def sdf_frame(self):
        """Materialize one frame SDF only when exporting/inspecting this condition."""
        return SC.signed_distance(self.R_valid, self._spacing, self._clip_mm)


class FamilyGeometry:
    """Shared F/source/crop/U and all declared PRE-only scenario conditions."""

    def record(self):
        hashes = {"frame_affine": _array_hash(self.frame_affine), "core": _array_hash(self.core),
                  "support": _array_hash(self.support), "union": _array_hash(self.union),
                  "F": _array_hash(self.field), "weight": _array_hash(self.weight),
                  "U": _array_hash(self.coverage), "source": _array_hash(self.source),
                  "crop_coverage": _array_hash(self.crop["covered_yx"])}
        crop = {"crop_mm": self.crop["crop_mm"], "out_px": self.crop["out_px"],
                "pixel_mm": self.crop["pixel_mm"],
                "axes": [{"start": axis["start"], "voxel_sha256": _array_hash(axis["voxel"]),
                          "valid_sha256": _array_hash(axis["valid"]), "nearest_sha256": _array_hash(axis["nearest"])}
                         for axis in self.crop["axes"]]}
        identity = {"settings": self.settings, "hashes": hashes, "input_hashes": self.input_hashes, "crop": crop,
                    "start": self.start, "slices": self.slices,
                    "conditions": {key: self.records[key]["delta_RAS_mm"] for key in sorted(self.records)}}
        family_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {"source": "PRE_ONLY_FIXED_K_A1", "frame": "registered_common_RAS_mm", "settings": self.settings,
                "shape_zyx": list(self.core.shape), "spacing_zyx_mm": self.spacing.tolist(),
                "frame_affine": self.frame_affine.tolist(), "start": self.start, "slices": self.slices,
                "halo_clipped": self.halo_clipped, "crop_check": self.crop_check, "crop": crop,
                "levels": list(self.levels), "hashes": hashes, "input_hashes": self.input_hashes, "family_sha256": family_hash,
                "conditions": self.records}

    def sha256(self):
        return self.record()["family_sha256"]


def build_family(arrays, scenarios, *, cfg):
    """Build every declared q=1 translation, never reading a POST field.

    Raw R includes dilation's frame intersection before PRE support. The full
    template denominator is supplied by translate_template before either clip.
    Dilation is computed before frame cropping, so an exterior template still
    contributes the correct boundary-neighbourhood inside the frame.
    """
    settings = _config(cfg)
    pre, spacing = _pre_arrays(arrays)
    if not isinstance(scenarios, dict) or not scenarios or any(not isinstance(key, str) for key in scenarios):
        raise ValueError("Declare a nonempty string-keyed scenario family before generation")
    parsed = {}
    for key in sorted(scenarios):
        scenario = scenarios[key]
        delta = np.asarray(scenario["delta_RAS_mm"], float)
        if delta.shape != (3,) or not np.isfinite(delta).all() or float(scenario.get("q", 1.)) != 1.:
            raise ValueError("This pilot accepts finite RAS 3-vectors and q=1 only")
        parsed[key] = delta
    family = FamilyGeometry()
    family.settings, family.spacing = settings, spacing
    family.input_hashes = {key: _array_hash(pre[key]) for key in PRE_KEYS}
    family.support, family.frame_affine = pre["pre_foreground"], pre["frame_affine"]
    family.core = np.isin(pre["pre_label"], (1, 3))
    family.conditions, family.records, family.latent = {}, {}, {}
    # Dilation commutes with the effective nearest-grid translation at q=1.
    # Padding is for dilation support, not a change of the generation frame.
    pad = int(np.ceil(settings["margin_mm"] / min(spacing))) + 2
    padded_core = np.pad(family.core, pad)
    padded_affine = family.frame_affine.copy()
    padded_affine[:3, 3] -= padded_affine[:3, :3] @ np.full(3, pad)
    dilated_padded = SC.dilate_mm(padded_core, spacing, settings["margin_mm"])
    frame = tuple(slice(pad, pad + size) for size in family.core.shape)
    # R(1,0) is included even if the caller did not name a zero scenario.
    family.union = dilated_padded[frame] & family.support
    for key, delta in parsed.items():
        template, transform = translate_template(family.core, family.frame_affine, delta, q=1.)
        moved_dilation, _ = translate_template(dilated_padded, padded_affine, delta, q=1.)
        raw = moved_dilation[frame]
        valid = raw & family.support
        full = transform["unclipped_reference_voxels"]
        supported = int((template & family.support).sum())
        # Integer lost/full preserves the inclusive .05 boundary (1-.95 can
        # round above .05 and reject a template with exactly five percent lost).
        clipping = (full - supported) / full if full else None
        problems = []
        if not full or not template.any():
            problems.append("EMPTY_TEMPLATE")
        if clipping is None or clipping > settings["max_clip_fraction"]:
            problems.append("TEMPLATE_CLIP")
        if not valid.any():
            problems.append("EMPTY_VALID_REGION")
        record = {"id": key, "delta_RAS_mm": delta.tolist(), "q": 1., "transform": transform,
                  "clip_fraction": clipping, "clip_denominator": "full unclipped rasterized template",
                  "supported_template_voxels": supported, "raw_R_voxels": int(raw.sum()),
                  "valid_R_voxels": int(valid.sum()), "R_support_removed_voxels": int((raw & ~family.support).sum()),
                  "valid": False, "problems": problems}
        condition = ConditionGeometry(record, None, _packed(raw), _packed(valid), family.core.shape,
                                      family.core, family.frame_affine, spacing, settings["sdf_clip_mm"])
        family.conditions[key], family.records[key] = condition, record
        family.union |= valid
    del dilated_padded, padded_core
    family.field, family.weight, distance = SC.edit_field(family.union, family.support, spacing, settings["ramp_mm"])
    family.distance = distance.astype(np.float32)
    family.F = family.field
    family.start, family.slices, family.halo_clipped = SC.generation_extent(family.field, settings["halo_slices"])
    family.zs = slice(family.start, family.start + family.slices)
    family.crop = make_crop_map(family.support, crop_mm=settings["crop_mm"], out_px=settings["out_px"])
    family.coverage = np.zeros(family.core.shape, bool)
    family.coverage[family.zs] = family.crop["covered_yx"][None]
    family.U = family.coverage
    outside_crop = ~family.crop["covered_yx"][None]
    family.crop_check = {"r_union_outside_crop": int((family.union & outside_crop).sum()),
                         "f_outside_crop": int((family.field & outside_crop).sum()),
                         "halo_clipped_by_frame": family.halo_clipped}
    family.crop_check["status"] = ("CROP_FIX_REQUIRED" if family.crop_check["r_union_outside_crop"]
                                    or family.crop_check["f_outside_crop"] else "OK")
    family.source, family.levels = SC.source_image(pre, settings["level_f"])
    latent_hashes = {}
    for key, condition in family.conditions.items():
        valid = condition.R_valid
        sdf = condition.sdf_frame()
        latent = SC.latent_sdf(sdf, family.crop, family.zs, settings["cell"])
        check = SC.negative_support(valid, latent, family.crop, family.zs, settings["cell"])
        condition.latent_sdf = latent
        family.latent[key] = latent
        record = condition.record
        record.update(negative_support=check, sdf_latent_sha256=_array_hash(latent),
                      sdf_frame_sha256=_array_hash(sdf), R_raw_sha256=_array_hash(condition.R_raw),
                      R_valid_sha256=_array_hash(valid), R_outside_crop_voxels=int((valid & outside_crop).sum()))
        if record["R_outside_crop_voxels"]:
            record["problems"].append("REGION_OUTSIDE_CROP")
        if family.crop_check["status"] != "OK":
            record["problems"].append("SHARED_FIELD_OUTSIDE_CROP")
        if not check["pass"]:
            record["problems"].append("NO_NEGATIVE_LATENT_COMPONENT_SUPPORT")
        latent_hashes.setdefault(record["sdf_latent_sha256"], []).append(key)
    for group in latent_hashes.values():
        for key in group:
            other = [name for name in group if not np.array_equal(parsed[key], parsed[name])]
            if other:
                family.records[key]["condition_collisions"] = other
                family.records[key]["problems"].append("CONDITION_COLLISION")
    for record in family.records.values():
        record["problems"] = sorted(set(record["problems"]))
        record["valid"] = not record["problems"]
    return family


def feasible_pairs(records, magnitude=10.):
    """Choose a fixed pair from input geometry only, never generation outputs.

    Returned mapping has R/A/S rows. Both signs valid -> symmetric; one valid
    sign -> zero/that sign; otherwise input-ineligible. IDs are discovered from
    physical delta rather than a compiler naming convention.
    """
    magnitude = float(magnitude)
    if not np.isfinite(magnitude) or magnitude <= 0:
        raise ValueError("A positive finite magnitude in mm is required")

    def find(delta):
        found = [key for key in sorted(records) if np.allclose(records[key]["delta_RAS_mm"], delta, rtol=0, atol=1e-8)]
        return found[0] if found else None

    zero = find(np.zeros(3))
    result = {}
    for index, axis in enumerate("RAS"):
        vector = np.eye(3)[index] * magnitude
        negative, positive = find(-vector), find(vector)
        valid_zero = zero is not None and bool(records[zero].get("valid", False))
        valid_minus = negative is not None and bool(records[negative].get("valid", False))
        valid_plus = positive is not None and bool(records[positive].get("valid", False))
        row = {"axis": axis, "magnitude_mm": magnitude, "zero_id": zero,
               "negative_id": negative, "positive_id": positive,
               "eligible": False, "stratum": "INPUT_INELIGIBLE", "endpoint_ids": [], "command_span_mm": None,
               "sign": None, "unit_RAS": np.eye(3)[index].tolist(), "problems": []}
        if valid_zero and valid_minus and valid_plus:
            row.update(eligible=True, stratum="symmetric", endpoint_ids=[negative, positive], command_span_mm=2*magnitude)
        elif valid_zero and (valid_minus or valid_plus):
            sign, endpoint = (1, positive) if valid_plus else (-1, negative)
            row.update(eligible=True, stratum="one_sided", endpoint_ids=[zero, endpoint],
                       command_span_mm=magnitude, sign=sign)
        else:
            row["problems"] = (["ZERO_CONDITION_INVALID_OR_MISSING"] if not valid_zero
                               else ["NO_VALID_SIGN_AT_DECLARED_MAGNITUDE"])
        result[axis] = row
    return result
