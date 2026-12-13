"""EXP-2026-022 B1 (card ``experiments/registry/EXP-2026-022.md``): the PRE-only scenario geometry on the 1-mm frame,
its lock, and the TRAIN-only coverage evaluator that opens POST labels only after the lock. CPU only.

PRE bundle (handoff §3.2 allowlist). ``split_pre_bundle`` is the only reader of a mixed export on the PRE path: it
checks the file's SHA-256 against the sidecar and the caller's expectation, then reads exactly ``PRE_KEYS`` from the
archive (never a POST key) and only the frame fields, role and identity of the sidecar. ``PreCase`` holds the four PRE
arrays (read-only copies), the alias, the role (``train`` or ``val``; ``test`` is refused) and ``sha256``, a hash of
the schema and the arrays only (an alias with the same content hashes the same: duplicate detection). ``write_pre_bundle``
/ ``read_pre_bundle`` store a PreCase as an npz of the PRE arrays plus a strict schema record.

Frame (handoff §3.2, Q03). The frame affine must be finite, end in (0, 0, 0, 1) and have the identity rotation, i.e.
the RAS 1-mm frame: flips, axis swaps (even with equal shapes), rotations and other spacings are refused, as is a
sidecar affine or shape that disagrees with the arrays (the export's qform/sform analogue). Corner and centre voxels
round-trip through world coordinates within 1e-4 mm.

Geometry (card B1.2–B1.5), all on the whole frame:
- A = the PRE foreground of the export; H = ``scaffold.core_mask(pre_label)`` (IDs 1 and 3, as 017); T = PRE IDs 1, 2
  and 3. |T outside A| is reported before any intersection; T outside A is never edited and never counted as loss of
  H. Case stops (no re-centring, flip, largest-focus choice or dropping of small foci): UNKNOWN_ONTOLOGY (a label ID
  outside 0–3), MISSING_CORE (H empty), H_OUTSIDE_A, UNSUPPORTED_FOV, and the tiling reasons of
  ``k1_tiled_sampling`` (FRAME_SMALLER_THAN_TILE, BOX_SMALLER_THAN_TILE).
- K0 = H. K1s: per 26-connected component of H, the voxels whose distance to the nearest voxel outside the component
  is > 2 mm, the space beyond the frame counting as outside (``skeleton_geometry.erode_mm``); a component the erosion
  erases is kept whole and logged PRESERVED_SMALL_CORE; a component with no voxel left is a code error. The change band
  D = (K0 minus K1s) ∩ A; the K pair is NA when D is empty (K1S_EQUALS_K0) or under 50 voxels (B2.4,
  CHANGE_BAND_UNDER_50); K0 is still scored. No ID 3 is ever drawn.
- G_pre = ANY8(dilate(H, 2 mm)) with ``k1_joint_refine_geometry.cell_any`` (cells from frame index 0, the upsampled
  mask); F = [dilate(T, 8 mm) ∪ dilate(G_pre, 3 mm)] ∩ A; alpha = min(1, d / 3 mm), d the distance to the nearest voxel
  outside F with the space beyond the frame outside (020's ``alpha_map``); U(K) = dilate(K, 3 mm) ∩ A. Dilations are
  ``edt(~mask) <= mm`` (``skeleton_geometry.dilate_mm``, the same rule as 020's ``dilate_within``). K ⊂ F and U ⊆ F are
  checked with counts (a violation stops the case as K_OR_U_OUTSIDE_F; nothing is clipped silently).
- K1 crop: 192 mm, 512 px (``representation.make_crop_map`` on A). z band: bbox(F) on z plus 8 slices on each side,
  cut at the frame with the cut recorded. UNSUPPORTED_FOV when F or U(K) (K0 and, when the pair is valid, K1s) has a
  voxel outside the crop's covered columns (017's U rule); the latent footprint of U on the band is reported. The crop
  never moves toward a target and no slice is zero-filled.
- Tiles: ``k1_tiled_sampling.tile_origins`` over F inside the generated box (z band × the bounding box of the crop's
  covered columns, see that module's choices).
- Lock: one SHA-256 over the geometry version, the PreCase hash, K0, K1s, F, alpha, every U array present (U_K0; U_K1s
  only when the K pair is valid), the tile origins, the band and the box, computed before any target is read
  (``verify_lock`` recomputes it). The arrays are hashed with their names, so adding or dropping a U breaks the lock.

PRE-only entry. ``pre_scenario_inputs`` accepts only a ``PreCase``, its locked ``PreGeometry``, a ``Scenario`` (K0 or
K1s, presence 0 or 1) and an integer seed, and returns the band arrays, band-relative tiles, the seed's single band
noise draw (020's ``initial_noise``) and a cache key. No POST array, path or metadata can reach it.

TRAIN-only coverage (card B1.6). ``read_train_reference`` opens the POST arrays of a TRAIN export only for a READY
geometry whose lock verifies; ``train_coverage`` reports ID 2 / ID 3 in F, intact pieces in F and in the alpha core,
rET outside F (still misses in paired scoring), F over A, F outside the POST support, thin pieces (in-plane thickness
< 3 mm, 020's rule) and their measurability (020's ``reference_components`` eligibility: complete, in the alpha = 1
core, >= 20 shell voxels, |POST contrast| >= 0.05), and, when K1's soft cavity p is supplied, the W coverage and the
observed-train containment of card C22-04 (descriptive). ``coverage_decision`` applies the B1.6 stops: fewer than 24
cases with K0, < 90% of the pooled TRAIN ID 3 voxels in F, or a positive case with no ID 3 voxel in F; and the tiny
question is INCONCLUSIVE when no thin piece is measurable.

Choices where the card is not explicit (literal reading, recorded here):
- "Không biết ontology" is read as a label ID outside 0–3 (the export's documented IDs).
- The thin-piece measurability uses A's eligibility rule (card 021/020 "Điều kiện đủ") on the whole frame.
- "W có thể bao phủ" is read as the share of W = {p >= 0.5} inside F plus the C22-04 containment counts of K_obs.
- Laterality is the sign of the RAS x offset of H's centroid from the centre of A's bounding box (descriptive).

Nothing here prints or stores a patient ID: cases carry aliases; the caller keeps the alias map privately.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import k1_joint_refine_geometry as KG
from .k1_tiled_sampling import STRIDE, TILE, TilingError, tile_origins
from .representation import make_crop_map
from .scaffold import core_mask
from .skeleton_geometry import dilate_mm, erode_mm, footprint

SCHEMA = "k1-022-pre-bundle-v1"
GEOMETRY_VERSION = "k1-022-pre-geometry-v2"  # v2: the lock also hashes the U arrays (v1 locks and cache keys are void)
PRE_KEYS = ("pre_image", "pre_label", "pre_foreground", "frame_affine")
POST_KEYS = ("post_image", "label", "post_foreground", "post_support")
ROLES = ("train", "val")  # the PRE path never takes a test case
LABEL_IDS = (0, 1, 2, 3)
TUMOUR_IDS = (1, 2, 3)
EDEMA_ID, RET_ID = 2, 3
FULL = np.ones((3, 3, 3), bool)

K1S_ERODE_MM = 2.0
G_DILATE_MM = 2.0
CELL_MM = 8
F_T_DILATE_MM = 8.0
F_G_DILATE_MM = 3.0
ALPHA_RAMP_MM = 3.0
U_DILATE_MM = 3.0
BAND_MARGIN_SLICES = 8
CROP_MM, OUT_PX = 192.0, 512
MIN_CHANGE_BAND_VOXELS = 50  # card B2.4: D needs >= 50 voxels
THIN_MM = 3.0  # card B1.6: thin pieces < 3 mm
COVERAGE_MIN_FRACTION = 0.90  # card B1.6
EXPECTED_TRAIN = 24  # card B1.6 and the handoff roster
W_THRESHOLD = 0.5
_ALIAS = re.compile(r"[A-Z]{1,3}[0-9]{1,3}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


class PreBundleError(ValueError):
    """A mixed export or PRE bundle that the PRE path refuses."""


class LockError(ValueError):
    """A geometry whose lock is missing or does not verify."""


# ------------------------------------------------------------------------------------------------ hashes ----

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def pre_arrays_sha256(arrays, schema=SCHEMA):
    """SHA-256 over the schema and the PRE arrays (names, dtypes, shapes, bytes) in name order."""
    digest = hashlib.sha256(schema.encode())
    digest.update(KG.arrays_sha256({name: arrays[name] for name in PRE_KEYS}).encode())
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------- frame ----

def world_of(index_zyx, affine):
    """RAS mm of a voxel index (Z, Y, X) through an XYZ affine."""
    z, y, x = (float(v) for v in index_zyx)
    return (np.asarray(affine, float) @ np.array([x, y, z, 1.0]))[:3]


def index_of(world, affine):
    """The (Z, Y, X) index (float) of a RAS mm point."""
    xyz = np.linalg.solve(np.asarray(affine, float), np.array([*np.asarray(world, float), 1.0]))[:3]
    return np.array([xyz[2], xyz[1], xyz[0]])


def check_frame(affine, shape_zyx, *, sidecar_frame=None):
    """A record of the frame checks; raises ``PreBundleError`` for anything but the RAS 1-mm frame of the arrays."""
    affine = np.asarray(affine, float)
    shape = tuple(int(n) for n in shape_zyx)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise PreBundleError("The frame affine must be a finite 4 x 4 matrix")
    if not np.allclose(affine[3], (0, 0, 0, 1), atol=1e-9):
        raise PreBundleError("The frame affine's last row must be (0, 0, 0, 1)")
    if abs(float(np.linalg.det(affine[:3, :3]))) < 1e-9:
        raise PreBundleError("The frame affine is not invertible")
    if not np.allclose(affine[:3, :3], np.eye(3), atol=1e-6):
        raise PreBundleError("The frame is not the RAS 1-mm frame (a flip, axis swap, rotation or other spacing)")
    if len(shape) != 3 or min(shape) < 1:
        raise PreBundleError("The frame shape must be a nonempty [Z, Y, X]")
    if sidecar_frame is not None:
        side_affine = np.asarray(sidecar_frame.get("affine_ras"), float)
        if side_affine.shape != (4, 4) or not np.allclose(side_affine, affine, atol=1e-6):
            raise PreBundleError("The sidecar and array affines disagree (qform/sform conflict)")
        if tuple(int(n) for n in sidecar_frame.get("shape_xyz", ())) != shape[::-1]:
            raise PreBundleError("The sidecar frame shape disagrees with the arrays")
    corners = [np.array(c) * (np.array(shape) - 1) for c in np.ndindex(2, 2, 2)] + [(np.array(shape) - 1) / 2.0]
    worst = max(float(np.abs(index_of(world_of(c, affine), affine) - c).max()) for c in corners)
    if worst > 1e-4:
        raise PreBundleError("Voxel/world round trip error above 1e-4")
    return {"rotation": "identity", "spacing_mm": [1.0, 1.0, 1.0], "shape_zyx": list(shape),
            "origin_ras_mm": [float(v) for v in affine[:3, 3]], "round_trip_max_error": worst}


# ------------------------------------------------------------------------------------------- PRE bundle ----

@dataclass(frozen=True)
class PreCase:
    """The PRE-only bundle of one case: read-only arrays on the RAS 1-mm frame and their hash."""

    alias: str
    role: str
    pre_image: np.ndarray = field(repr=False)
    pre_label: np.ndarray = field(repr=False)
    pre_foreground: np.ndarray = field(repr=False)
    frame_affine: np.ndarray = field(repr=False)
    sha256: str = ""
    schema: str = SCHEMA

    def arrays(self):
        return {name: getattr(self, name) for name in PRE_KEYS}


@dataclass(frozen=True)
class Scenario:
    """A declared scenario: the frame K (``K0`` or ``K1s``) and the requested rET presence h (0 or 1)."""

    frame: str
    presence: int

    def __post_init__(self):
        if self.frame not in ("K0", "K1s"):
            raise ValueError("The scenario frame is K0 or K1s")
        if isinstance(self.presence, bool) or self.presence not in (0, 1):
            raise ValueError("The scenario presence is the integer 0 or 1")


def _readonly(array):
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


def make_pre_case(alias, role, arrays):
    """A validated ``PreCase`` from exactly the four PRE arrays (an allowlist: any other key is refused)."""
    if not isinstance(alias, str) or _ALIAS.fullmatch(alias) is None:
        raise PreBundleError("An alias is 1-3 capitals and 1-3 digits (never a patient ID)")
    if role not in ROLES:
        raise PreBundleError(f"The PRE path takes roles {ROLES} only")
    if not isinstance(arrays, dict) or set(arrays) != set(PRE_KEYS):
        raise PreBundleError(f"A PRE bundle holds exactly {PRE_KEYS}")
    image = np.asarray(arrays["pre_image"])
    label = np.asarray(arrays["pre_label"])
    foreground = np.asarray(arrays["pre_foreground"])
    if image.ndim != 3 or not image.size or image.dtype.kind != "f":
        raise PreBundleError("pre_image must be a nonempty floating [Z, Y, X] volume")
    if label.shape != image.shape or foreground.shape != image.shape:
        raise PreBundleError("The PRE arrays must share one frame")
    if not np.isfinite(image).all() or float(image.min()) < 0.0 or float(image.max()) > 1.0:
        raise PreBundleError("pre_image must be finite in [0, 1]")
    if label.dtype.kind not in "iu":
        raise PreBundleError("pre_label must hold integer IDs")
    if not np.isin(foreground, (0, 1)).all():
        raise PreBundleError("pre_foreground must be binary")
    affine = np.asarray(arrays["frame_affine"], float)
    check_frame(affine, image.shape)
    clean = {"pre_image": image.astype(np.float32), "pre_label": label.copy(),
             "pre_foreground": foreground.astype(bool), "frame_affine": affine}
    return PreCase(alias=alias, role=role, sha256=pre_arrays_sha256(clean),
                   **{name: _readonly(value) for name, value in clean.items()})


def split_pre_bundle(npz_path, sidecar_path, *, alias, role, member, expected_sha256):
    """``(PreCase, source)`` from a mixed export: only ``PRE_KEYS`` are read from the archive.

    The file must hash to ``expected_sha256`` (before and after the read) and to the sidecar's ``npz_sha256``; the
    sidecar's role and identity must match. ``member`` is private (never stored or printed)."""
    if role not in ROLES:
        raise PreBundleError(f"The PRE path takes roles {ROLES} only")
    if not isinstance(expected_sha256, str) or _SHA.fullmatch(expected_sha256) is None:
        raise PreBundleError("expected_sha256 must be a lowercase SHA-256")
    side = json.loads(Path(sidecar_path).read_text(encoding="utf-8-sig"))
    if not isinstance(side, dict):
        raise PreBundleError("The sidecar must be a JSON object")
    frame, side_role, side_member, side_sha = side.get("frame"), side.get("role"), side.get("patient"), side.get("npz_sha256")
    del side  # nothing else of the sidecar (POST registration, windows, coverage) goes further
    if side_role != role or side_member != member or side_sha != expected_sha256 or not isinstance(frame, dict):
        raise PreBundleError("The sidecar's role, identity or hash does not match")
    if file_sha256(npz_path) != expected_sha256:
        raise PreBundleError("The export does not hash to the expected SHA-256")
    with np.load(npz_path, allow_pickle=False) as archive:
        missing = [name for name in PRE_KEYS if name not in archive.files]
        if missing:
            raise PreBundleError(f"PRE keys missing: {missing}")
        arrays = {name: np.array(archive[name], copy=True) for name in PRE_KEYS}
    if file_sha256(npz_path) != expected_sha256:
        raise PreBundleError("The export changed while it was read")
    check_frame(arrays["frame_affine"], np.asarray(arrays["pre_label"]).shape, sidecar_frame=frame)
    case = make_pre_case(alias, role, arrays)
    return case, {"npz_sha256": expected_sha256, "sidecar_sha256": file_sha256(sidecar_path),
                  "keys_read": list(PRE_KEYS)}


def write_pre_bundle(case, path):
    """Write a PreCase as a new npz (never replaces a file); returns the file's SHA-256."""
    if not isinstance(case, PreCase):
        raise TypeError("write_pre_bundle takes a PreCase")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path.name}: a PRE bundle is never rewritten")
    record = {"schema": case.schema, "alias": case.alias, "role": case.role, "sha256": case.sha256,
              "keys": list(PRE_KEYS)}
    buffer = io.BytesIO()
    np.savez(buffer, schema_json=np.frombuffer(json.dumps(record, sort_keys=True).encode(), np.uint8),
             **case.arrays())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def read_pre_bundle(path, *, expected_sha256=None):
    """A PreCase from a PRE bundle file: exactly the PRE keys and a strict schema record, hashes rechecked."""
    path = Path(path)
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise PreBundleError("The PRE bundle does not hash to the expected SHA-256")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {*PRE_KEYS, "schema_json"}:
            raise PreBundleError("A PRE bundle holds exactly the PRE keys and its schema record")
        raw = np.asarray(archive["schema_json"])
        arrays = {name: np.array(archive[name], copy=True) for name in PRE_KEYS}
    if raw.dtype != np.uint8 or raw.ndim != 1:
        raise PreBundleError("The schema record must be UTF-8 bytes")
    record = json.loads(raw.tobytes().decode("utf-8"))
    expected = {"schema": str, "alias": str, "role": str, "sha256": str, "keys": list}
    if not isinstance(record, dict) or set(record) != set(expected) or any(
            not isinstance(record[k], t) for k, t in expected.items()):
        raise PreBundleError("The schema record has the wrong keys or types")
    if record["schema"] != SCHEMA or record["keys"] != list(PRE_KEYS):
        raise PreBundleError("Unknown PRE bundle schema")
    case = make_pre_case(record["alias"], record["role"], arrays)
    if case.sha256 != record["sha256"]:
        raise PreBundleError("The PRE arrays do not match the recorded hash")
    return case


# ------------------------------------------------------------------------------------------- geometry ----

def _components(mask):
    labels, count = ndimage.label(np.asarray(mask, bool), structure=FULL)
    return labels, count


def _bbox(mask):
    points = np.argwhere(mask)
    if not len(points):
        return None
    return [[int(a), int(b)] for a, b in zip(points.min(axis=0), points.max(axis=0) + 1)]


def pre_regions(case):
    """``(arrays {H, T, A}, record, stop reasons)`` of a PreCase (card B1.2)."""
    label, a = np.asarray(case.pre_label), np.asarray(case.pre_foreground, bool)
    affine = np.asarray(case.frame_affine, float)
    ids = sorted(int(v) for v in np.unique(label))
    stops = []
    if not set(ids) <= set(LABEL_IDS):
        stops.append("UNKNOWN_ONTOLOGY")
    h = core_mask(label)
    t = np.isin(label, TUMOUR_IDS)
    record = {"label_ids": ids, "A_voxels": int(a.sum()), "A_bbox_zyx": _bbox(a),
              "H_voxels": int(h.sum()), "T_voxels": int(t.sum()),
              "H_outside_A_voxels": int((h & ~a).sum()), "T_outside_A_voxels": int((t & ~a).sum())}
    labels, count = _components(h)
    record["H_components"] = int(count)
    if not h.any():
        stops.append("MISSING_CORE")
    if record["H_outside_A_voxels"]:
        stops.append("H_OUTSIDE_A")
    if h.any() and a.any():
        points = np.argwhere(h).mean(axis=0)
        lo, hi = np.argwhere(a).min(axis=0), np.argwhere(a).max(axis=0)
        h_ras, a_ras = world_of(points, affine), world_of((lo + hi) / 2.0, affine)
        offset = float(h_ras[0] - a_ras[0])
        record.update(H_centroid_ras_mm=[round(float(v), 3) for v in h_ras],
                      A_bbox_centre_ras_mm=[round(float(v), 3) for v in a_ras],
                      laterality={"ras_x_offset_mm": round(offset, 3),
                                  "side": "right" if offset > 0 else ("left" if offset < 0 else "midline")},
                      H_bbox_zyx=_bbox(h), H_bbox_mm=KG.bbox_mm(h, (1.0, 1.0, 1.0)),
                      H_touches_frame_border=bool(h[0].any() or h[-1].any() or h[:, 0].any() or h[:, -1].any()
                                                  or h[:, :, 0].any() or h[:, :, -1].any()))
    return {"H": h, "T": t, "A": a, "H_labels": labels}, record, stops


def k_scenarios(h, a, h_labels=None, spacing=(1.0, 1.0, 1.0)):
    """``(K0, K1s, record)``: K1s by per-component erosion of 2 mm with PRESERVED_SMALL_CORE (card B1.3)."""
    h, a = np.asarray(h, bool), np.asarray(a, bool)
    labels, count = (_components(h) if h_labels is None else (h_labels, int(h_labels.max())))
    k1s = np.zeros(h.shape, bool)
    rows = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        component = labels == index
        kept = erode_mm(component, K1S_ERODE_MM, spacing)
        preserved = not kept.any()
        if preserved:
            kept = component
        k1s |= kept
        rows.append({"component": index, "voxels_K0": int(component.sum()), "voxels_K1s": int(kept.sum()),
                     "status": "PRESERVED_SMALL_CORE" if preserved else "ERODED",
                     "bbox_zyx": [[int(s.start), int(s.stop)] for s in box]})
    check_components_kept(labels, k1s)
    change = h & ~k1s & a
    na = None
    if not change.any():
        na = "K1S_EQUALS_K0"
    elif int(change.sum()) < MIN_CHANGE_BAND_VOXELS:
        na = "CHANGE_BAND_UNDER_50"
    record = {"components": rows, "components_total": int(count),
              "hard_erosion_erased": sum(row["status"] == "PRESERVED_SMALL_CORE" for row in rows),
              "K0_voxels": int(h.sum()), "K1s_voxels": int(k1s.sum()), "change_band_voxels": int(change.sum()),
              "pair_na": na}
    return h.copy(), k1s, record


def check_components_kept(labels, k1s):
    """Raise when a component of H has no voxel left in K1s (card B1.3: a code error)."""
    labels = np.asarray(labels)
    present = set(np.unique(labels[labels > 0]).tolist())
    kept = set(np.unique(labels[np.asarray(k1s, bool) & (labels > 0)]).tolist())
    lost = sorted(present - kept)
    if lost:
        raise AssertionError(f"K1s lost component(s) {lost}: a code error")


def edit_geometry(h, t, a, spacing=(1.0, 1.0, 1.0)):
    """``(arrays {G_pre, F, alpha, F_old}, record)`` on the whole frame (card B1.4)."""
    h, t, a = (np.asarray(v, bool) for v in (h, t, a))
    _, g_pre, _ = KG.cell_any(dilate_mm(h, G_DILATE_MM, spacing), CELL_MM)
    f_t = dilate_mm(t, F_T_DILATE_MM, spacing)
    f = (f_t | dilate_mm(g_pre, F_G_DILATE_MM, spacing)) & a
    f_old = f_t & a  # descriptive: the earlier F (dilate(T, 8 mm) ∩ A)
    alpha, _ = KG.alpha_map(f, KG.check_unit_spacing(spacing), ALPHA_RAMP_MM)
    record = {"G_pre_voxels": int(g_pre.sum()), "G_pre_blockwise_constant": KG.blockwise_constant(g_pre, CELL_MM),
              "F_voxels": int(f.sum()), "F_old_voxels": int(f_old.sum()), "F_gain_over_old": int(f.sum() - f_old.sum()),
              "alpha_core_voxels": int((alpha >= 1.0).sum())}
    return {"G_pre": g_pre, "F": f, "alpha": alpha, "F_old": f_old}, record


def u_of(k, a, spacing=(1.0, 1.0, 1.0)):
    """U(K) = dilate(K, 3 mm) ∩ A."""
    return dilate_mm(np.asarray(k, bool), U_DILATE_MM, spacing) & np.asarray(a, bool)


def z_band(f, slices, margin=BAND_MARGIN_SLICES):
    """The PRE-only z band: bbox(F) on z plus ``margin`` slices each side, cut at the frame (recorded)."""
    zs = np.flatnonzero(np.asarray(f, bool).any(axis=(1, 2)))
    if not len(zs):
        raise ValueError("F is empty")
    lo, hi = int(zs[0]), int(zs[-1]) + 1
    start, stop = lo - int(margin), hi + int(margin)
    return {"f_z": [lo, hi], "start": max(0, start), "stop": min(int(slices), stop), "slices": min(int(slices), stop)
            - max(0, start), "cut_low": start < 0, "cut_high": stop > int(slices), "margin": int(margin)}


def regions_report(k, u, f, a):
    """Voxel counts of the partition K, U minus K, F minus U, outside F (all and inside A)."""
    k, u, f, a = (np.asarray(v, bool) for v in (k, u, f, a))
    parts = {"K": k, "U_minus_K": u & ~k, "F_minus_U": f & ~u, "outside_F": ~f}
    return {name: {"voxels": int(m.sum()), "in_A": int((m & a).sum())} for name, m in parts.items()}


def crop_support(a, f, us, band):
    """``(crop, record)``: the K1 crop on A and the UNSUPPORTED_FOV check of F and each U in ``us`` (name -> mask)."""
    crop = make_crop_map(np.asarray(a, bool), crop_mm=CROP_MM, out_px=OUT_PX)
    covered = crop["covered_yx"]
    record = {"crop_mm": CROP_MM, "out_px": OUT_PX, "excluded_A_voxels": int(crop["excluded_foreground_voxels"]),
              "F_outside_crop_voxels": int((np.asarray(f, bool) & ~covered[None]).sum()), "U": {}}
    zs = slice(band["start"], band["stop"])
    for name, u in us.items():
        u = np.asarray(u, bool)
        out = int((u & ~covered[None]).sum())
        entry = {"outside_crop_voxels": out, "voxels": int(u.sum())}
        if not out:
            entry["latent_footprint_voxels_in_band"] = int(footprint(u[zs], crop, tuple(u.shape[1:])).sum())
            entry["outside_band_voxels"] = int(u.sum() - u[zs].sum())
        record["U"][name] = entry
    ys, xs = np.flatnonzero(covered.any(axis=1)), np.flatnonzero(covered.any(axis=0))
    record["covered_box_yx"] = [[int(ys[0]), int(ys[-1]) + 1], [int(xs[0]), int(xs[-1]) + 1]]
    record["unsupported_fov"] = bool(record["F_outside_crop_voxels"] or any(
        e["outside_crop_voxels"] or e.get("outside_band_voxels", 0) for e in record["U"].values()))
    return crop, record


@dataclass
class PreGeometry:
    """The locked PRE-only geometry of one case (or its stop reasons)."""

    alias: str
    role: str
    case_sha256: str
    status: str
    stop_reasons: tuple
    record: dict
    arrays: dict = field(repr=False, default_factory=dict)
    tiles: np.ndarray = field(repr=False, default=None)
    band: dict = None
    box: tuple = None
    lock_sha256: str = None


def lock_sha256(case_sha256, arrays, tiles, band, box):
    """The B1.6 lock: geometry version, PreCase hash, K0, K1s, F, alpha, every ``U_*`` array present in ``arrays``
    (U_K0 always, U_K1s only when the K pair is valid: the U that ``pre_scenario_inputs`` hands to sampling), tiles,
    band and box. ``KG.arrays_sha256`` hashes each array's name, dtype, shape and bytes, so the set of U names is part
    of the lock: changing, dropping or adding a U changes it."""
    us = {name: arrays[name] for name in arrays if name.startswith("U_")}
    digest = hashlib.sha256(GEOMETRY_VERSION.encode())
    digest.update(case_sha256.encode())
    digest.update(KG.arrays_sha256({"K0": arrays["K0"], "K1s": arrays["K1s"], "F": arrays["F"],
                                    "alpha": arrays["alpha"], **us, "tiles": np.asarray(tiles, np.int64)}).encode())
    digest.update(_json_sha256({"band": [band["start"], band["stop"]], "box": [list(b) for b in box],
                                "tile": list(TILE), "stride": list(STRIDE)}).encode())
    return digest.hexdigest()


def verify_lock(geometry):
    """Raise ``LockError`` unless the geometry is READY and its lock recomputes exactly."""
    if not isinstance(geometry, PreGeometry) or geometry.status != "READY" or geometry.lock_sha256 is None:
        raise LockError("No locked READY geometry")
    if lock_sha256(geometry.case_sha256, geometry.arrays, geometry.tiles, geometry.band, geometry.box) != (
            geometry.lock_sha256):
        raise LockError("The geometry no longer matches its lock")
    return geometry.lock_sha256


def build_pre_geometry(case):
    """The locked PRE-only geometry of a PreCase (card B1.2-B1.6); a stopped case keeps its record and reasons."""
    if not isinstance(case, PreCase):
        raise TypeError("The PRE path takes a PreCase only")
    spacing = KG.check_unit_spacing((1.0, 1.0, 1.0))
    check_frame(case.frame_affine, case.pre_label.shape)
    regions, record, stops = pre_regions(case)

    def stopped(reasons):
        return PreGeometry(alias=case.alias, role=case.role, case_sha256=case.sha256, status="STOPPED",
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
    record["regions"] = {name: regions_report(k0 if name == "K0" else k1s, u, f, a) for name, u in us.items()}
    if any(containment.values()):
        return stopped(["K_OR_U_OUTSIDE_F"])
    band = z_band(f, h.shape[0])
    record["band"] = band
    _, record["crop"] = crop_support(a, f, us, band)
    if record["crop"]["unsupported_fov"]:
        return stopped(["UNSUPPORTED_FOV"])
    box = ((band["start"], band["stop"]), *(tuple(v) for v in record["crop"]["covered_box_yx"]))
    try:
        tiles, record["tiles"] = tile_origins(f, box)
    except TilingError as error:
        return stopped([error.reason])
    arrays = {"H": h, "T": t, "A": a, "K0": k0, "K1s": k1s, "G_pre": edit["G_pre"], "F": f, "alpha": edit["alpha"],
              "F_old": edit["F_old"], **{f"U_{name}": u for name, u in us.items()}}
    lock = lock_sha256(case.sha256, arrays, tiles, band, box)
    return PreGeometry(alias=case.alias, role=case.role, case_sha256=case.sha256, status="READY", stop_reasons=(),
                       record=record, arrays=arrays, tiles=tiles, band=band, box=box, lock_sha256=lock)


def scenario_cache_key(lock, scenario, seed):
    """The cache key of a PRE-only scenario output: the lock, K, h and the seed only (no POST, no ID)."""
    return _json_sha256({"geometry_version": GEOMETRY_VERSION, "lock": lock, "frame": scenario.frame,
                         "presence": int(scenario.presence), "seed": int(seed)})


def pre_scenario_inputs(case, geometry, scenario, seed):
    """The PRE-only inputs of one scenario on the generated box: arrays cut to the box, box-relative tiles, the seed's
    single band noise draw and the cache key. Takes a PreCase, its locked geometry, a Scenario and an int seed only."""
    from .k1_joint_refine_model import initial_noise

    if not isinstance(case, PreCase) or not isinstance(geometry, PreGeometry) or not isinstance(scenario, Scenario):
        raise TypeError("The PRE path takes a PreCase, its PreGeometry and a Scenario only")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("The seed must be an integer")
    if geometry.case_sha256 != case.sha256 or geometry.alias != case.alias:
        raise LockError("The geometry belongs to another PreCase")
    lock = verify_lock(geometry)
    if scenario.frame == "K1s" and geometry.record["K"]["pair_na"] is not None:
        raise ValueError(f"K1s is NA for this case ({geometry.record['K']['pair_na']})")
    box = tuple(slice(int(a), int(b)) for a, b in geometry.box)
    k = geometry.arrays[scenario.frame][box]
    shape = tuple(int(s.stop - s.start) for s in box)
    tiles = np.asarray(geometry.tiles, np.int64) - np.array([s.start for s in box], np.int64)
    return {"K": k, "U": geometry.arrays[f"U_{scenario.frame}"][box], "F": geometry.arrays["F"][box],
            "alpha": geometry.arrays["alpha"][box], "pre_image": np.asarray(case.pre_image)[box],
            "tiles": tiles, "box": [list(b) for b in geometry.box], "noise": initial_noise(int(seed), shape),
            "presence": int(scenario.presence), "cache_key": scenario_cache_key(lock, scenario, seed), "lock": lock}


# -------------------------------------------------------------------------------- TRAIN-only evaluator ----

@dataclass(frozen=True)
class EvalReference:
    """The TRAIN POST arrays opened by the evaluator after the lock."""

    alias: str
    role: str
    label: np.ndarray = field(repr=False)
    post_support: np.ndarray = field(repr=False)
    post_foreground: np.ndarray = field(repr=False)
    post_image: np.ndarray = field(repr=False)
    source_sha256: str = ""


def read_train_reference(npz_path, sidecar_path, *, geometry, member, expected_sha256):
    """The POST arrays of a TRAIN export, opened only for a READY geometry whose lock verifies (card B1.6)."""
    verify_lock(geometry)
    if geometry.role != "train":
        raise PreBundleError("The coverage evaluator opens TRAIN references only")
    side = json.loads(Path(sidecar_path).read_text(encoding="utf-8-sig"))
    if (side.get("role") != "train" or side.get("patient") != member or side.get("npz_sha256") != expected_sha256
            or file_sha256(npz_path) != expected_sha256):
        raise PreBundleError("The TRAIN reference's role, identity or hash does not match")
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in POST_KEYS}
    shape = tuple(geometry.arrays["F"].shape)
    if any(arrays[name].shape != shape for name in POST_KEYS):
        raise PreBundleError("The POST arrays are not on the geometry's frame")
    label = arrays["label"]
    if label.dtype.kind not in "iu" or not np.isin(label, LABEL_IDS).all() or (label == 1).any():
        raise PreBundleError("The POST label must hold IDs 0, 2, 3 (the export has no ID 1)")
    post = arrays["post_image"]
    if not np.isfinite(post).all() or float(post.min()) < 0.0 or float(post.max()) > 1.0:
        raise PreBundleError("post_image must be finite in [0, 1]")
    return EvalReference(alias=geometry.alias, role="train", label=_readonly(label),
                         post_support=_readonly(arrays["post_support"].astype(bool)),
                         post_foreground=_readonly(arrays["post_foreground"].astype(bool)),
                         post_image=_readonly(post.astype(np.float32)), source_sha256=expected_sha256)


def train_coverage(geometry, reference, *, p=None):
    """The B1.6 coverage record of one TRAIN case (``p``: K1's soft cavity on the frame, optional)."""
    verify_lock(geometry)
    if not isinstance(reference, EvalReference) or reference.role != "train" or reference.alias != geometry.alias:
        raise PreBundleError("The coverage evaluator takes the TRAIN reference of the same case")
    f, alpha, a = geometry.arrays["F"], geometry.arrays["alpha"], geometry.arrays["A"]
    label = np.asarray(reference.label)
    id2, id3 = label == EDEMA_ID, label == RET_ID
    support = np.asarray(reference.post_support, bool)
    record = {"alias": geometry.alias, "lock_sha256": geometry.lock_sha256,
              "ID2_voxels": int(id2.sum()), "ID2_in_F": int((id2 & f).sum()),
              "ID3_voxels": int(id3.sum()), "ID3_in_F": int((id3 & f).sum()),
              "ID3_outside_F": int((id3 & ~f).sum()), "positive": bool(id3.any()),
              "F_voxels": int(f.sum()), "A_voxels": int(a.sum()), "F_over_A": float(f.sum() / max(int(a.sum()), 1)),
              "F_outside_post_support": int((f & ~support).sum()),
              "F_old_ID3_in": int((id3 & geometry.arrays["F_old"]).sum())}
    pieces = []
    if id3.any():
        rows, _, _ = KG.reference_components(label, label, (0, 0, 0), alpha, a & support,
                                             reference.post_image, (1.0, 1.0, 1.0))
        labels, _ = _components(id3)
        for row in rows:
            component = labels == row["component"]
            thin = row["in_plane_thickness_mm"] is not None and row["in_plane_thickness_mm"] < THIN_MM
            touches = bool(component[0].any() or component[-1].any() or component[:, 0].any()
                           or component[:, -1].any() or component[:, :, 0].any() or component[:, :, -1].any())
            pieces.append({"piece": row["component"], "voxels": row["voxels"],
                           "in_F_voxels": int((component & f).sum()), "intact_in_F": row["fraction_in_F"] >= 1.0,
                           "intact_in_core": bool(row["in_alpha_core"]), "touches_frame_border": touches,
                           "in_plane_thickness_mm": row["in_plane_thickness_mm"], "thin_lt_3mm": bool(thin),
                           "shell_voxels": row["shell_voxels"], "post_contrast": row["post_contrast"],
                           "measurable": bool(row["eligible"]), "not_measurable_because": row["not_eligible_because"]})
    record["pieces"] = pieces
    record["pieces_total"] = len(pieces)
    record["pieces_intact_in_F"] = sum(p_["intact_in_F"] for p_ in pieces)
    record["pieces_intact_in_core"] = sum(p_["intact_in_core"] for p_ in pieces)
    record["pieces_thin"] = sum(p_["thin_lt_3mm"] for p_ in pieces)
    record["pieces_thin_measurable"] = sum(p_["thin_lt_3mm"] and p_["measurable"] for p_ in pieces)
    if p is None:
        record["W"] = {"status": "NA", "reason": "K1's soft cavity p was not supplied"}
    else:
        p = np.asarray(p, np.float32)
        if p.shape != f.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("p must be finite in [0, 1] on the frame")
        w = p >= W_THRESHOLD
        k_obs = KG.cell_any(w, CELL_MM)[1] & a
        u_obs = u_of(k_obs, a)
        record["W"] = {"status": "OK", "W_voxels": int(w.sum()), "W_in_F": int((w & f).sum()),
                       "W_outside_A": int((w & ~a).sum()), "K_obs_voxels": int(k_obs.sum()),
                       "K_obs_outside_F": int((k_obs & ~f).sum()), "U_K_obs_outside_F": int((u_obs & ~f).sum()),
                       "W_in_A_outside_K_obs": int((w & a & ~k_obs).sum())}
    return record


def coverage_decision(records, *, k0_ready, expected_cases=EXPECTED_TRAIN):
    """The B1.6 stops over the TRAIN records: K0 for every case, >= 90% pooled ID 3 in F, every positive case with
    ID 3 in F; the tiny question INCONCLUSIVE when no thin piece is measurable."""
    id3 = sum(r["ID3_voxels"] for r in records)
    in_f = sum(r["ID3_in_F"] for r in records)
    positives = [r for r in records if r["positive"]]
    positives_in_f = [r for r in positives if r["ID3_in_F"] > 0]
    fraction = in_f / id3 if id3 else None
    gates = {"K0_all_cases": {"pass": int(k0_ready) == int(expected_cases), "value": int(k0_ready),
                              "expected": int(expected_cases)},
             "ID3_in_F_fraction": {"pass": fraction is not None and fraction >= COVERAGE_MIN_FRACTION,
                                   "value": fraction, "ID3_in_F": in_f, "ID3_total": id3,
                                   "minimum": COVERAGE_MIN_FRACTION},
             "every_positive_has_ID3_in_F": {"pass": bool(positives) and len(positives_in_f) == len(positives),
                                             "value": len(positives_in_f), "positives": len(positives)}}
    thin_measurable = sum(r["pieces_thin_measurable"] for r in records)
    return {"gates": gates, "decision": "PASS" if all(g["pass"] for g in gates.values()) else "STOP_EXPANSION",
            "failed": [name for name, g in gates.items() if not g["pass"]],
            "tiny_question": "MEASURABLE" if thin_measurable else "INCONCLUSIVE",
            "thin_pieces": sum(r["pieces_thin"] for r in records), "thin_pieces_measurable": thin_measurable}


# ----------------------------------------------------------------------------------- TRAIN-only preflight ----

# Card B1, "Kiểm khả thi trước khi viết code B" (PRE_F_QC_20261212): the numbers the preflight must reproduce.
CARD_PRE_F_QC_20261212 = {"H_components": 82, "H_outside_A_voxels": 0, "T_outside_A_voxels": 4636,
                          "T_outside_A_cases": 9, "hard_erosion_erased_components": 51, "hard_erosion_cases": 15,
                          "change_band_ge_50_cases": 24, "ID3_in_F": 6101, "ID3_total": 6108, "F_old_ID3_in": 6101,
                          "positives_with_ID3_in_F": 7, "positives": 7, "F_in_crop_and_post_support_cases": 24,
                          "F_gain_min": 74, "F_gain_max": 22122}


def _unique_path(folder, name):
    path = Path(folder) / name
    stem, suffix, n = path.stem, path.suffix, 2
    while path.exists():
        path = Path(folder) / f"{stem}_{n}{suffix}"
        n += 1
    return path


def train_preflight(root, out_dir, *, bundle_path=None, bundle_sha256=None, say=print):
    """The B1 preflight on the accepted TRAIN roster only (no val/test file is opened): PRE bundle → geometry → lock →
    TRAIN reference → coverage, per case; aggregates compared with the card's PRE_F_QC_20261212 numbers. Writes two
    small JSON files to ``out_dir`` (the summary, and the private alias map) and returns the summary."""
    import time

    from .joint_pixel_data import POLICY_SHA256, SPLIT_SHA256_LF, _roster

    started = time.perf_counter()
    root, out_dir = Path(root), Path(out_dir)
    members, hashes = _roster(root, SPLIT_SHA256_LF, POLICY_SHA256)
    aliases = {member: f"TR{index:02d}" for index, member in enumerate(members, start=1)}
    bundle, by_sha, bundle_status = None, {}, {"status": "NA", "reason": "no bundle path given"}
    if bundle_path is not None:
        bundle_path = Path(bundle_path)
        if not bundle_path.is_file():
            bundle_status = {"status": "NA", "reason": "the bundle file is not on this machine"}
        elif bundle_sha256 is None or file_sha256(bundle_path) != bundle_sha256:
            bundle_status = {"status": "NA", "reason": "the bundle does not hash to the expected SHA-256"}
        else:
            from .text3d_gpu_data import load_bundle

            bundle = load_bundle(bundle_path)
            by_sha = {source["npz_sha256"]: alias for alias, source in bundle.metadata["source_exports"].items()}
            bundle_status = {"status": "OK", "sha256": bundle_sha256, "cases": len(by_sha)}
    manifest = json.loads((root / "manifest/case_manifest.json").read_text(encoding="utf-8"))["patients"]
    rows, coverages, timing = [], [], {}
    for member in members:
        alias = aliases[member]
        folder = root / "export_v1" / "train"
        npz, side = folder / f"{member}.npz", folder / f"{member}.json"
        expected = json.loads(side.read_text(encoding="utf-8-sig"))["npz_sha256"]
        case, _ = split_pre_bundle(npz, side, alias=alias, role="train", member=member, expected_sha256=expected)
        geometry = build_pre_geometry(case)
        rec = geometry.record
        row = {"alias": alias, "status": geometry.status, "stop_reasons": list(geometry.stop_reasons),
               "pre_bundle_sha256": case.sha256, "lock_sha256": geometry.lock_sha256,
               "export_in_k1_bundle": (expected in by_sha) if bundle is not None else None,
               "H_components": rec["H_components"], "H_outside_A_voxels": rec["H_outside_A_voxels"],
               "T_outside_A_voxels": rec["T_outside_A_voxels"], "laterality": rec.get("laterality"),
               "label_ids": rec["label_ids"]}
        if geometry.status == "READY":
            k, fr = rec["K"], rec["F"]
            row.update(K={key: k[key] for key in ("components_total", "hard_erosion_erased", "K0_voxels",
                                                  "K1s_voxels", "change_band_voxels", "pair_na")},
                       K_components=[{key: c[key] for key in ("component", "voxels_K0", "voxels_K1s", "status")}
                                     for c in k["components"]],
                       F=fr, containment=rec["containment"], regions=rec["regions"], band=rec["band"],
                       crop={key: rec["crop"][key] for key in ("excluded_A_voxels", "F_outside_crop_voxels", "U",
                                                              "covered_box_yx", "unsupported_fov")},
                       tiles={key: rec["tiles"][key] for key in ("tiles", "grid_tiles", "f_bbox", "box")})
            reference = read_train_reference(npz, side, geometry=geometry, member=member, expected_sha256=expected)
            p = bundle.p(by_sha[expected]) if bundle is not None and expected in by_sha else None
            coverage = train_coverage(geometry, reference, p=p)
            if p is None and bundle is not None:
                coverage["W"] = {"status": "NA", "reason": "the export is not in K1's bundle"}
            coverages.append(coverage)
            row["coverage"] = coverage
            entry = manifest.get(member, {}).get("timing", {})
            key = (entry.get("calendar_day_bin"), entry.get("hours_stratum"), "positive" if coverage["positive"]
                   else "negative")
            timing[key] = timing.get(key, 0) + 1
        rows.append(row)
        say(f"{alias}: {geometry.status} {list(geometry.stop_reasons) or ''}")
    ready = [r for r in rows if r["status"] == "READY"]
    observed = {"H_components": sum(r["H_components"] for r in rows),
                "H_outside_A_voxels": sum(r["H_outside_A_voxels"] for r in rows),
                "T_outside_A_voxels": sum(r["T_outside_A_voxels"] for r in rows),
                "T_outside_A_cases": sum(r["T_outside_A_voxels"] > 0 for r in rows),
                "hard_erosion_erased_components": sum(r["K"]["hard_erosion_erased"] for r in ready),
                "hard_erosion_cases": sum(r["K"]["hard_erosion_erased"] > 0 for r in ready),
                "change_band_ge_50_cases": sum(r["K"]["pair_na"] is None for r in ready),
                "ID3_in_F": sum(c["ID3_in_F"] for c in coverages), "ID3_total": sum(c["ID3_voxels"] for c in coverages),
                "F_old_ID3_in": sum(c["F_old_ID3_in"] for c in coverages),
                "positives_with_ID3_in_F": sum(c["positive"] and c["ID3_in_F"] > 0 for c in coverages),
                "positives": sum(c["positive"] for c in coverages),
                "F_in_crop_and_post_support_cases": sum(
                    r["crop"]["F_outside_crop_voxels"] == 0 and r["coverage"]["F_outside_post_support"] == 0
                    for r in ready),
                "F_gain_min": min((r["F"]["F_gain_over_old"] for r in ready), default=None),
                "F_gain_max": max((r["F"]["F_gain_over_old"] for r in ready), default=None)}
    comparison = {key: {"card": CARD_PRE_F_QC_20261212[key], "observed": observed[key],
                        "match": observed[key] == CARD_PRE_F_QC_20261212[key]} for key in CARD_PRE_F_QC_20261212}
    w_rows = [c["W"] for c in coverages if c["W"]["status"] == "OK"]
    w_summary = {"cases": len(w_rows), **{key: sum(w[key] for w in w_rows) for key in (
        "W_voxels", "W_in_F", "W_outside_A", "K_obs_voxels", "K_obs_outside_F", "U_K_obs_outside_F",
        "W_in_A_outside_K_obs")}} if w_rows else {"cases": 0}
    summary = {"card": "EXP-2026-022 B1", "kind": "TRAIN-only CPU preflight (descriptive; not a run of B)",
               "geometry_version": GEOMETRY_VERSION, "pre_bundle_schema": SCHEMA, "roster": {
                   "accepted_train": len(members), "split_sha256_lf": hashes["split_sha256_lf"],
                   "policy_sha256": hashes["policy_sha256"]},
               "cases_ready": len(ready), "cases_stopped": len(rows) - len(ready),
               "stop_reasons": sorted({reason for r in rows for reason in r["stop_reasons"]}),
               "comparison_with_card": comparison, "all_card_numbers_match": all(v["match"] for v in comparison.values()),
               "decision_B1_6": coverage_decision(coverages, k0_ready=len(ready)),
               "z_band_slices": {r["alias"]: r["band"]["slices"] for r in ready},
               "z_band_cut": {r["alias"]: [r["band"]["cut_low"], r["band"]["cut_high"]] for r in ready},
               "tiles_per_case": {r["alias"]: r["tiles"]["tiles"] for r in ready},
               "k1_bundle": bundle_status, "W_coverage_C22_04": w_summary,
               "timing_by_day_bin_hours_stratum_rET": [{"calendar_day_bin": k[0], "hours_stratum": k[1],
                                                        "rET": k[2], "cases": n} for k, n in sorted(
                                                            timing.items(), key=lambda kv: tuple(map(str, kv[0])))],
               "cases": rows, "seconds": round(time.perf_counter() - started, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = _unique_path(out_dir, "b1_preflight_summary.json")
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True, allow_nan=False), encoding="utf-8")
    alias_path = _unique_path(out_dir, "alias_map_PRIVATE.json")
    alias_path.write_text(json.dumps({alias: member for member, alias in aliases.items()}, indent=1, sort_keys=True),
                          encoding="utf-8")
    summary["written"] = {"summary": summary_path.name, "alias_map": alias_path.name}
    return summary
