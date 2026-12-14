"""EXP-2026-029 geometry (card §2, §2.2, §8.1.1): the PRE-only scenario geometry on the source RAS 1-mm frame, the
model frame chosen from PRE only, its exact inverse, physical ROI mapping and the PRE lock. CPU only, numpy.

Reused, not copied (``k1_pre_scenario``): ``check_frame`` (identity rotation = RAS 1 mm; flips, LPS, axis swaps, other
spacings and a sidecar affine/shape that disagrees with the arrays are refused), ``pre_regions`` (A, H, T and the stops
UNKNOWN_ONTOLOGY, MISSING_CORE, H_OUTSIDE_A), ``k_scenarios`` (K0 = H, K1s per 26-component 2-mm erosion with
PRESERVED_SMALL_CORE, the pair NA rules), ``edit_geometry`` (G_pre = ANY8(dilate(H, 2 mm)) with cells from source index
0, F = (dilate(T, 8 mm) ∪ dilate(G_pre, 3 mm)) ∩ A, alpha = min(1, d / 3 mm)) and ``u_of`` (U(K) = dilate(K, 3 mm) ∩
A). The containment stop K_OR_U_OUTSIDE_F is re-applied with the same counts. NOT inherited from
``build_pre_geometry`` (EXP022/K1 only): K1's 192-mm / 512-px 2D crop and its UNSUPPORTED_FOV stop, the z band, the
tiling stops and the EXP022 lock (which hashes tiles, band and box). EXP029 replaces them with the model frame below.

Model frame (card §2.2). Per axis, the bbox of A ∪ T ∪ F in source indices, widened by ``margin`` voxels (8 mm) on
each side; size = max(192, ceil(extent / 64) * 64); origin = low - floor(extra / 2), so an odd extra voxel goes to the
high-index side. The origin is signed: the model grid may extend beyond the source frame (geometric padding, filled
with the background value and flagged by ``inside_source``), or cut source voxels that lie outside it (flagged by
``covered_source``; the bbox of A is always inside). Model affine = source affine @ translation(origin). One case per
batch when shapes differ (``check_batch``); nothing is ever padded to match another case.

Lock: SHA-256 over the geometry version, the PreCase hash, K0, K1s, F, alpha and every U array present (names, dtype,
shape, bytes), the model frame record and the PRE level {mu, brain}. ``verify_lock`` recomputes it. It is computed from
the PreCase only, before any POST read; run-level items (config, seed, code) are hashed on top by the runner.

Choices where the card is not explicit (recorded): the level {mu, brain} (``scaffold.fill_value`` and the PRE median
over A, as ``cavity_test.test_inputs`` lines 47-48) is PRE-only and therefore computed and locked here, not after the
POST read; the frame parameters are arguments only so tests can use small grids, and the record carries them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .. import k1_joint_refine_geometry as KG
from ..k1_pre_scenario import (
    LockError,
    PreBundleError,
    PreCase,
    check_frame,
    edit_geometry,
    k_scenarios,
    pre_regions,
    u_of,
)
from ..scaffold import fill_value

GEOMETRY_VERSION = "msf3d-029-pre-geometry-v1"
MARGIN_MM = 8
MIN_SIZE = 192
MULTIPLE = 64
LATENT_FACTOR = 8
LOCKED_ARRAYS = ("K0", "K1s", "F", "alpha", "U_K0", "U_K1s")

__all__ = ["GEOMETRY_VERSION", "GeometryError", "LockError", "ModelFrame", "PreBundleError", "PreGeometry3D",
           "build_geometry", "check_batch", "lock_sha256", "model_frame", "verify_lock"]


class GeometryError(ValueError):
    """A model-frame or batch request the geometry refuses."""


def _json_sha256(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _bbox(mask):
    points = np.argwhere(np.asarray(mask, bool))
    if not len(points):
        return None
    return [[int(lo), int(hi)] for lo, hi in zip(points.min(axis=0), points.max(axis=0) + 1)]


# ------------------------------------------------------------------------------------------------ frame ----

@dataclass(frozen=True)
class ModelFrame:
    """The model grid of one case, chosen from PRE only. Indices are [Z, Y, X]; affines map (x, y, z, 1) to RAS mm."""

    source_shape_zyx: tuple
    source_affine: tuple = field(repr=False)
    origin_zyx: tuple = ()
    shape_zyx: tuple = ()
    bbox_zyx: tuple = ()
    params: tuple = (("margin", MARGIN_MM), ("minimum", MIN_SIZE), ("multiple", MULTIPLE))

    @property
    def source_affine_array(self):
        return np.array(self.source_affine, float)

    @property
    def affine(self):
        """The model grid's affine: source affine @ translation by the signed origin (x, y, z order)."""
        shift = np.eye(4)
        shift[:3, 3] = np.asarray(self.origin_zyx, float)[::-1]
        return self.source_affine_array @ shift

    @property
    def latent_shape_zyx(self):
        return tuple(n // LATENT_FACTOR for n in self.shape_zyx)

    def _overlap(self):
        """(source slices, model slices) of the voxels the two grids share."""
        src, mdl = [], []
        for origin, size, n in zip(self.origin_zyx, self.shape_zyx, self.source_shape_zyx):
            lo, hi = max(0, origin), min(n, origin + size)
            if lo >= hi:
                raise GeometryError("The model grid does not overlap the source frame")
            src.append(slice(lo, hi))
            mdl.append(slice(lo - origin, hi - origin))
        return tuple(src), tuple(mdl)

    def _check(self, array, shape, name):
        array = np.asarray(array)
        if array.ndim < 3 or tuple(array.shape[-3:]) != tuple(shape):
            raise GeometryError(f"{name} must end in {tuple(shape)}, got {tuple(array.shape)}")
        return array

    def to_model(self, array, fill=0):
        """A source-frame array ``[..., Z, Y, X]`` on the model grid (crop and/or pad with ``fill``; dtype kept)."""
        array = self._check(array, self.source_shape_zyx, "The source array")
        out = np.full(array.shape[:-3] + tuple(self.shape_zyx), fill, dtype=array.dtype)
        src, mdl = self._overlap()
        out[(Ellipsis, *mdl)] = array[(Ellipsis, *src)]
        return out

    def to_source(self, array, fill=0):
        """The exact inverse of ``to_model`` on the covered source voxels; uncovered source voxels get ``fill``."""
        array = self._check(array, self.shape_zyx, "The model array")
        out = np.full(array.shape[:-3] + tuple(self.source_shape_zyx), fill, dtype=array.dtype)
        src, mdl = self._overlap()
        out[(Ellipsis, *src)] = array[(Ellipsis, *mdl)]
        return out

    def inside_source(self):
        """Model-grid bool: True where the voxel lies inside the source frame (not geometric padding)."""
        out = np.zeros(self.shape_zyx, bool)
        out[self._overlap()[1]] = True
        return out

    def covered_source(self):
        """Source-frame bool: True where the source voxel lies inside the model grid."""
        out = np.zeros(self.source_shape_zyx, bool)
        out[self._overlap()[0]] = True
        return out

    def world_of_model(self, index_zyx):
        """RAS mm of a model-grid index (Z, Y, X)."""
        z, y, x = (float(v) for v in index_zyx)
        return (self.affine @ np.array([x, y, z, 1.0]))[:3]

    def model_index_of(self, world_ras):
        """The model-grid index (Z, Y, X, float) of a RAS mm point."""
        xyz = np.linalg.solve(self.affine, np.array([*np.asarray(world_ras, float), 1.0]))[:3]
        return xyz[::-1].copy()

    def roi_to_model(self, start_zyx, shape_zyx, *, world_start_ras=None, atol=1e-6):
        """A source ROI (start, shape) on the model grid, by index arithmetic AND through physical coordinates (the
        source affine to RAS mm, the model affine back); both must agree. ``world_start_ras`` (e.g. a patch affine's
        translation) is a third, independent anchor that must agree too. Refuses an ROI that leaves the model grid."""
        start = np.asarray(start_zyx, np.int64)
        shape = np.asarray(shape_zyx, np.int64)
        if start.shape != (3,) or shape.shape != (3,) or (shape < 1).any():
            raise GeometryError("An ROI needs a 3D start and a positive 3D shape")
        by_index = start - np.asarray(self.origin_zyx, np.int64)
        world = self.source_affine_array @ np.array([*start[::-1].astype(float), 1.0])
        by_world = self.model_index_of(world[:3])
        if np.abs(by_world - by_index).max() > atol:
            raise GeometryError("The ROI's index and physical mappings disagree")
        anchor_error = None
        if world_start_ras is not None:
            anchor = self.model_index_of(world_start_ras)
            anchor_error = float(np.abs(anchor - by_index).max())
            if anchor_error > atol:
                raise GeometryError("The ROI's physical anchor disagrees with its index mapping")
        if (by_index < 0).any() or (by_index + shape > np.asarray(self.shape_zyx)).any():
            raise GeometryError("The ROI leaves the model grid")
        return {"start_zyx": [int(v) for v in by_index], "shape_zyx": [int(v) for v in shape],
                "world_start_ras_mm": [float(v) for v in world[:3]],
                "index_world_max_error": float(np.abs(by_world - by_index).max()),
                "anchor_max_error": anchor_error}

    def record(self):
        """JSON-safe record (part of the lock)."""
        src, mdl = self._overlap()
        return {"source_shape_zyx": list(self.source_shape_zyx), "source_affine": [list(r) for r in self.source_affine],
                "origin_zyx": list(self.origin_zyx), "shape_zyx": list(self.shape_zyx),
                "latent_shape_zyx": list(self.latent_shape_zyx), "affine": self.affine.tolist(),
                "bbox_zyx": [list(b) for b in self.bbox_zyx], "params": dict(self.params),
                "pad_low_zyx": [int(max(0, -o)) for o in self.origin_zyx],
                "pad_high_zyx": [int(max(0, o + s - n)) for o, s, n in zip(self.origin_zyx, self.shape_zyx,
                                                                          self.source_shape_zyx)],
                "crop_low_zyx": [int(max(0, o)) for o in self.origin_zyx],
                "crop_high_zyx": [int(max(0, n - o - s)) for o, s, n in zip(self.origin_zyx, self.shape_zyx,
                                                                           self.source_shape_zyx)],
                "overlap_source": [[s.start, s.stop] for s in src], "overlap_model": [[s.start, s.stop] for s in mdl],
                "spacing_mm": [1.0, 1.0, 1.0], "frame": "model_grid", "axes": "Z,Y,X"}


def model_frame(a, t, f, affine, *, sidecar_frame=None, margin=MARGIN_MM, minimum=MIN_SIZE, multiple=MULTIPLE):
    """The ModelFrame of a case from its PRE arrays A, T and F on the source frame (card §2.2)."""
    a, t, f = (np.asarray(v, bool) for v in (a, t, f))
    if a.ndim != 3 or t.shape != a.shape or f.shape != a.shape:
        raise GeometryError("A, T and F must share one [Z, Y, X] frame")
    check_frame(affine, a.shape, sidecar_frame=sidecar_frame)
    margin, minimum, multiple = int(margin), int(minimum), int(multiple)
    if margin < 0 or minimum < 1 or multiple < LATENT_FACTOR or multiple % LATENT_FACTOR or minimum % multiple:
        raise GeometryError("Frame parameters: margin >= 0, multiple a multiple of 8, minimum a multiple of it")
    box = _bbox(a | t | f)
    if box is None:
        raise GeometryError("A ∪ T ∪ F is empty: no model frame")
    origin, shape = [], []
    for lo, hi in box:
        low, extent = lo - margin, (hi - lo) + 2 * margin
        size = max(minimum, -(-extent // multiple) * multiple)
        origin.append(int(low - (size - extent) // 2))
        shape.append(int(size))
    affine = np.asarray(affine, float)
    return ModelFrame(source_shape_zyx=tuple(int(n) for n in a.shape), source_affine=tuple(map(tuple, affine.tolist())),
                      origin_zyx=tuple(origin), shape_zyx=tuple(shape), bbox_zyx=tuple(tuple(b) for b in box),
                      params=(("margin", margin), ("minimum", minimum), ("multiple", multiple)))


def check_batch(frames):
    """The common model shape of a batch; refuses frames of different shapes (one case per batch, never cross-case
    padding)."""
    frames = list(frames)
    if not frames or not all(isinstance(frame, ModelFrame) for frame in frames):
        raise GeometryError("A batch needs at least one ModelFrame")
    shapes = {tuple(frame.shape_zyx) for frame in frames}
    if len(shapes) != 1:
        raise GeometryError("Model shapes differ: one case per batch, no cross-case padding")
    return shapes.pop()


# ------------------------------------------------------------------------------------- PRE geometry ----

@dataclass(frozen=True)
class PreGeometry3D:
    """The locked PRE-only geometry of one case on its source frame, with its model frame (or the stop reasons)."""

    alias: str
    case_sha256: str
    status: str
    stop_reasons: tuple
    record: dict = field(repr=False)
    arrays: dict = field(repr=False, default_factory=dict)
    frame: ModelFrame = None
    level: dict = None
    lock_sha256: str = None


def _readonly(array):
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


def lock_sha256(case_sha256, arrays, frame_record, level):
    """The PRE lock (module docstring)."""
    names = [name for name in LOCKED_ARRAYS if name in arrays]
    if set(arrays) - set(LOCKED_ARRAYS) or not {"K0", "K1s", "F", "alpha", "U_K0"} <= set(names):
        raise LockError("The locked arrays are K0, K1s, F, alpha, U_K0 and U_K1s only")
    digest = hashlib.sha256(GEOMETRY_VERSION.encode())
    digest.update(str(case_sha256).encode())
    digest.update(KG.arrays_sha256({name: arrays[name] for name in names}).encode())
    digest.update(_json_sha256({"frame": frame_record, "level": level}).encode())
    return digest.hexdigest()


def verify_lock(geometry):
    """Raise ``LockError`` unless the geometry is READY and its lock recomputes exactly."""
    if not isinstance(geometry, PreGeometry3D) or geometry.status != "READY" or geometry.lock_sha256 is None:
        raise LockError("No locked READY EXP-2026-029 geometry")
    if not isinstance(geometry.frame, ModelFrame):
        raise LockError("The geometry has no model frame")
    if lock_sha256(geometry.case_sha256, geometry.arrays, geometry.frame.record(), geometry.level) != (
            geometry.lock_sha256):
        raise LockError("The geometry no longer matches its lock")
    return geometry.lock_sha256


def pre_level(case):
    """The PRE level {mu, brain}: ``scaffold.fill_value`` and the PRE median over A (``cavity_test.test_inputs``)."""
    pre = np.asarray(case.pre_image, np.float32)
    a = np.asarray(case.pre_foreground, bool)
    return {"mu": float(fill_value(pre, a)), "brain": float(np.median(np.asarray(pre, np.float64)[a]))}


def build_geometry(case, *, margin=MARGIN_MM, minimum=MIN_SIZE, multiple=MULTIPLE):
    """The locked PRE-only geometry of a PreCase (card §2.1-§2.2); a stopped case keeps its record and reasons."""
    if not isinstance(case, PreCase):
        raise TypeError("The PRE geometry takes a PreCase only")
    spacing = KG.check_unit_spacing((1.0, 1.0, 1.0))
    check_frame(case.frame_affine, case.pre_label.shape)
    regions, record, stops = pre_regions(case)

    def stopped(reasons):
        return PreGeometry3D(alias=case.alias, case_sha256=case.sha256, status="STOPPED",
                             stop_reasons=tuple(reasons), record=record)

    if stops:
        return stopped(stops)
    h, t, a = regions["H"], regions["T"], regions["A"]
    k0, k1s, record["K"] = k_scenarios(h, a, regions["H_labels"], spacing)
    edit, record["F"] = edit_geometry(h, t, a, spacing)
    f = edit["F"]
    us = {"K0": u_of(k0, a, spacing)}
    if record["K"]["pair_na"] is None:
        us["K1s"] = u_of(k1s, a, spacing)
    containment = {"K0_outside_F": int((k0 & ~f).sum()), "K1s_outside_F": int((k1s & ~f).sum()),
                   **{f"U_{name}_outside_F": int((u & ~f).sum()) for name, u in us.items()}}
    record["containment"] = containment
    record["U_voxels"] = {name: int(u.sum()) for name, u in us.items()}
    if any(containment.values()):
        return stopped(["K_OR_U_OUTSIDE_F"])
    frame = model_frame(a, t, f, case.frame_affine, margin=margin, minimum=minimum, multiple=multiple)
    level = pre_level(case)
    arrays = {"K0": k0, "K1s": k1s, "F": f, "alpha": edit["alpha"], **{f"U_{name}": u for name, u in us.items()}}
    arrays = {name: _readonly(value) for name, value in arrays.items()}
    record["frame"] = frame.record()
    record["level"] = level
    lock = lock_sha256(case.sha256, arrays, record["frame"], level)
    return PreGeometry3D(alias=case.alias, case_sha256=case.sha256, status="READY", stop_reasons=(), record=record,
                         arrays=arrays, frame=frame, level=level, lock_sha256=lock)
