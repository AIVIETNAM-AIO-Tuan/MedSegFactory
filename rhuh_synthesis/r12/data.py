"""TRAIN24 access shared by R1 (EXP-2026-043) and R2 (EXP-2026-044): card EXP043 §2.

Three separate readers, so a test can prove which one touched POST:

  ``Cohort.pre(alias)``      PRE only (``k1_pre_scenario.split_pre_bundle`` + the EXP022 geometry; R1 adds the
                             EXP029 model frame and checks that both builders give the same K0/U/F/alpha).
  ``TargetBuilder.build``    the ONLY reader of POST (image, expert IDs 0/2/3, support) and of the EXP010 soft cavity
                             p. Omega = F ∩ support, W = (p >= 0.5) ∩ (expert 0) ∩ Omega, Y_ref = expert IDs + ID1 on W,
                             26-connected ID3 pieces and the oracle detail attributes of §3.3.
  ``K1Backgrounds.get``      the 24 sealed K1 backgrounds of EXP041 (seed 11), read through the mount and checked
                             against the EXP041 receipt; never regenerated here.

Arrays are ZYX on the RAS 1 mm PRE grid; the affine maps XYZ to RAS mm. Aliases TR01..TR24 only.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import common as CM

PARENT_041 = "113443566b8b5e3af5c294283fd38983d430abbf28a0d727b472873a1808e226"
RUN_041 = ("EXP-2026-041", "EXP-2026-041_K1r_HYBRID16_r1")
K1_SEED = 11
STRUCTURE26 = np.ones((3, 3, 3), bool)
SOFT_ZIP = "text3d_gpu_inputs_20261205_r1.zip"
SOFT_ZIP_QC = ("qc", "text3d_gpu_inputs_20261205_r1", SOFT_ZIP)

# Card EXP043 §2.4 and runtime contract §2.2 (CPU counts of 21/12); a difference means another source or code path.
BASELINE = {"cases": 24, "positive": 7, "negative": 17, "id3_pieces": 14, "id3_pieces_intact_in_F": 13,
            "W_voxels": 280032, "id3_voxels": 6108, "id3_in_F": 6101, "id2_voxels": 925108, "id2_in_F": 920353,
            "K0_voxels": 943857, "U_voxels": 1470548, "F_voxels": 5987430, "A_voxels": 36099441,
            "F_slices": 1960, "U_slices": 1232, "tiles": 2176, "tiles_touching_U": 1730,
            "large": ["TR05", "TR09", "TR17", "TR20", "TR21"]}


# --------------------------------------------------------------------------------------------- PRE ----

@dataclass(frozen=True)
class PreItem:
    """PRE-only arrays of one TRAIN alias. Nothing here was derived from POST."""

    alias: str
    case: object = field(repr=False)           # k1_pre_scenario.PreCase
    g: object = field(repr=False)              # k1_pre_scenario.PreGeometry (EXP022: tiles, band, box, lock)
    geo3d: object = field(repr=False, default=None)   # msf3d.geometry.PreGeometry3D (R1 model frame)
    private: tuple = field(repr=False, default=())    # (npz path, sidecar path, member, npz sha) for the builder

    @property
    def pre(self):
        return np.asarray(self.case.pre_image, np.float32)

    @property
    def pre_label(self):
        return np.asarray(self.case.pre_label, np.uint8)

    @property
    def A(self):
        return np.asarray(self.case.pre_foreground, bool)

    @property
    def K0(self):
        return np.asarray(self.g.arrays["K0"], bool)

    @property
    def U(self):
        return np.asarray(self.g.arrays["U_K0"], bool)

    @property
    def F(self):
        return np.asarray(self.g.arrays["F"], bool)

    @property
    def T(self):
        return np.asarray(self.g.arrays["T"], bool)

    @property
    def alpha(self):
        return np.asarray(self.g.arrays["alpha"], np.float32)

    @property
    def affine(self):
        return np.asarray(self.case.frame_affine, np.float64)

    @property
    def tiles(self):
        return np.asarray(self.g.tiles, np.int64)

    @property
    def lock(self):
        return self.g.lock_sha256

    @property
    def npz_sha256(self):
        return self.private[3]

    @property
    def frame(self):
        CM.require(self.geo3d is not None, f"{self.alias}: no model frame was built (R1 only)")
        return self.geo3d.frame

    def record(self):
        rec = {"alias": self.alias, "lock": self.lock, "case_sha256": self.case.sha256, "npz_sha256": self.npz_sha256,
               "shape_zyx": list(self.F.shape), "tiles": len(self.g.tiles),
               "hashes": {k: CM.array_sha256(getattr(self, k)) for k in ("pre", "pre_label", "A", "K0", "U", "F",
                                                                           "alpha", "affine")}}
        if self.geo3d is not None:
            rec["frame"] = self.geo3d.frame.record()
            rec["lock3d"] = self.geo3d.lock_sha256
        return rec


def check_affine(affine, where):
    """The RAS 1 mm frame with an identity rotation (needed to name directions from array axes)."""
    a = np.asarray(affine, float)
    CM.require(a.shape == (4, 4) and np.allclose(a[:3, :3], np.eye(3), atol=1e-6, rtol=0)
               and np.allclose(a[3], (0, 0, 0, 1), atol=1e-9, rtol=0),
               f"{where}: expected the aligned RAS 1 mm XYZ affine (identity rotation)")
    return a


class Cohort:
    """The hash-checked TRAIN roster under ``home`` (MyDrive/RHUH-GBM) with the EXP037 science.data locks."""

    def __init__(self, home, data_cfg, *, soft_path=None):
        from ..msf3d import cohort as CO

        self.home = Path(home)
        self.root = self.home / "synthesis" / "EXP-2026-001"
        self.cfg = dict(data_cfg)
        CM.require(self.cfg["bundle_sha256"] == CO.SOFT_CAVITY_SHA256, "Soft-cavity bundle SHA differs from the pin")
        self.roster = CO.train_roster(self.root, expected=self.cfg["cases"], split_sha256=self.cfg["split_sha256_lf"],
                                      policy_sha256=self.cfg["policy_sha256"])
        CM.require(tuple(self.roster.aliases) == tuple(f"TR{i:02d}" for i in range(1, 25)),
                   "The TRAIN roster is not TR01..TR24")
        self._soft_path = Path(soft_path) if soft_path else None
        self._soft = None

    @property
    def aliases(self):
        return tuple(self.roster.aliases)

    def roster_record(self):
        return self.roster.record()

    def _paths(self, alias):
        member = self.roster.member_of(alias)
        prefix = self.root / "export_v1" / "train" / member
        array, side = prefix.with_suffix(".npz"), prefix.with_suffix(".json")
        meta = json.loads(side.read_text(encoding="utf-8-sig"))
        split, expected = meta.get("split_sha256"), meta.get("npz_sha256")
        del meta  # nothing else of the sidecar goes further
        CM.require(split == self.roster.hashes["split_sha256_lf"], f"{alias}: split hash differs from the roster")
        return array, side, member, expected

    def pre(self, alias, *, model_frame=False):
        """PRE of one alias (no POST byte is read). ``model_frame`` adds the EXP029 frame and checks equality."""
        from ..k1_pre_scenario import build_pre_geometry, split_pre_bundle

        CM.require(alias in self.aliases, f"{alias} is not a TRAIN alias")
        paths = self._paths(alias)
        array, side, member, expected = paths
        case, _ = split_pre_bundle(array, side, alias=alias, role="train", member=member, expected_sha256=expected)
        check_affine(case.frame_affine, alias)
        g = build_pre_geometry(case)
        CM.require(g.status == "READY" and len(g.tiles), f"{alias}: EXP022 geometry {g.status} {g.stop_reasons}")
        geo3d = None
        if model_frame:
            from ..msf3d.geometry import build_geometry

            geo3d = build_geometry(case)
            CM.require(geo3d.status == "READY", f"{alias}: model frame {geo3d.status} {geo3d.stop_reasons}")
            for key in ("K0", "F", "alpha", "U_K0"):
                CM.require(np.array_equal(np.asarray(geo3d.arrays[key]), np.asarray(g.arrays[key])),
                           f"{alias}: {key} differs between the EXP022 and EXP029 PRE builders")
        item = PreItem(alias=alias, case=case, g=g, geo3d=geo3d, private=paths)
        CM.require(not (item.U & ~item.F).any(), f"{alias}: U leaves F")
        CM.require(not (item.K0 & ~item.U).any(), f"{alias}: K0 leaves U")
        CM.require(not (item.F & ~item.A).any(), f"{alias}: F leaves A")
        return item

    def soft(self):
        """The EXP010 soft cavity bundle (hash-checked before it is opened); only the target builder calls it."""
        from ..msf3d import cohort as CO

        if self._soft is None:
            path = self._soft_path or self.home / SOFT_ZIP
            if not path.is_file():
                path = self.home.joinpath(*SOFT_ZIP_QC)
            CM.require(path.is_file(), f"Missing the soft-cavity bundle {SOFT_ZIP}")
            self._soft = CO.load_soft_cavity(path, self.root, expected_sha256=self.cfg["bundle_sha256"])
        return self._soft


# ------------------------------------------------------------------------------------------ targets ----

@dataclass(frozen=True)
class Target:
    """POST-derived arrays of one alias (training target and scoring reference only)."""

    alias: str
    post: np.ndarray = field(repr=False)      # float32 [0, 1]
    expert: np.ndarray = field(repr=False)    # uint8 IDs 0/2/3 (export)
    support: np.ndarray = field(repr=False)   # POST support
    soft: np.ndarray = field(repr=False)      # EXP010 p in [0, 1]
    omega: np.ndarray = field(repr=False)     # F ∩ support
    W: np.ndarray = field(repr=False)         # weak cavity (p >= 0.5) ∩ expert 0 ∩ Omega
    y_ref: np.ndarray = field(repr=False)     # 0 / 1 (= W) / 2 / 3
    h: int = 0
    pieces: tuple = ()                        # 26-connected ID3 pieces (whole label), dicts
    detail: dict = None                       # §3.3 oracle attributes (None for negatives)
    source_sha256: str = ""


def components(mask):
    """26-connected components labelled in ZYX scan order (ndimage), with voxel counts."""
    labels, count = ndimage.label(np.asarray(mask, bool), STRUCTURE26)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    return labels, count, sizes


def detail_of(id3_in_f, k0):
    """§3.3: count bin, size bin of the largest piece, axis sign from the K0 PRE centroid (oracle, TRAIN only).

    Largest piece by voxels, ties by the first label in ZYX scan order. Diameter (6V/pi)^(1/3) mm. Bins 1, 2, >=3
    (code 3) and <9, [9,12), >=12 mm (representatives 8, 11, 14). Direction: axis of the largest absolute offset of the
    piece centroid from the K0 centroid, ties Z, Y, X, sign only; a zero offset gives direction 0."""
    labels, count, sizes = components(id3_in_f)
    if count == 0:
        return None
    largest = int(np.flatnonzero(sizes == sizes.max())[0]) + 1
    volume = int(sizes[largest - 1])
    diameter = (6.0 * volume / math.pi) ** (1.0 / 3.0)
    centroid = np.argwhere(labels == largest).mean(axis=0)
    CM.require(np.asarray(k0, bool).any(), "Detail attributes need a non-empty K0")
    origin = np.argwhere(np.asarray(k0, bool)).mean(axis=0)
    offset = centroid - origin
    axis = int(np.argmax(np.abs(offset)))
    direction = [0, 0, 0]
    if abs(offset[axis]) > 0:
        direction[axis] = 1 if offset[axis] > 0 else -1
    count_code = min(int(count), 3)
    size_rep = 8 if diameter < 9 else 11 if diameter < 12 else 14
    return {"pieces": int(count), "count_code": count_code, "largest_voxels": volume,
            "largest_diameter_mm": float(diameter), "size_rep_mm": size_rep, "direction_zyx": direction,
            "offset_zyx_mm": [float(v) for v in offset]}


class TargetBuilder:
    """The only POST reader of R1/R2 (card EXP043 §2.4). It needs the PreItem whose lock it verifies."""

    def __init__(self, cohort):
        self.cohort = cohort
        self.reads = []  # aliases whose POST was opened (tests and the leakage audit read this)

    def build(self, item):
        from ..k1_pre_scenario import read_train_reference

        CM.require(isinstance(item, PreItem), "TargetBuilder.build takes a PreItem")
        array, side, member, sha = item.private
        ref = read_train_reference(array, side, geometry=item.g, member=member, expected_sha256=sha)
        self.reads.append(item.alias)
        soft = self.cohort.soft()
        p = np.asarray(soft.bundle.p(soft.by_sha[sha]), np.float32)
        f, a = item.F, item.A
        support = np.asarray(ref.post_support, bool)
        expert = np.asarray(ref.label, np.uint8)
        valid = a & support
        CM.require(p.shape == f.shape and float(p.min()) >= 0 and float(p.max()) <= 1, f"{item.alias}: bad soft p")
        CM.require(not (f & ~valid).any(), f"{item.alias}: POST support is missing inside F (data error; stop)")
        CM.require(not ((expert == 3) & ~support).any(), f"{item.alias}: ID3 outside the POST support")
        omega = f & support
        w = (p >= 0.5) & (expert == 0) & omega
        y_ref = expert.copy()
        y_ref[w] = 1
        id3 = expert == 3
        labels, count, sizes = components(id3)
        pieces = []
        for k in range(1, count + 1):
            m = labels == k
            box = ndimage.find_objects(m.astype(np.uint8))[0]
            pieces.append({"piece": k, "voxels": int(sizes[k - 1]), "in_F": int((m & f).sum()),
                           "complete_in_F": bool(not (m & ~f).any()),
                           "bbox": [[int(s.start), int(s.stop)] for s in box]})
        h = int(id3.any())
        detail = detail_of(id3 & omega, item.K0) if h else None
        CM.require(bool(h) == (detail is not None) or not (id3 & omega).any(),
                   f"{item.alias}: positive case without ID3 inside F")
        return Target(alias=item.alias, post=np.asarray(ref.post_image, np.float32), expert=expert, support=support,
                      soft=p, omega=omega, W=w, y_ref=y_ref, h=h, pieces=tuple(pieces), detail=detail,
                      source_sha256=sha)


def target_row(item, target):
    """Per-alias counts of the §2.4 checks (no voxel coordinates)."""
    f = item.F
    id3, id2 = target.expert == 3, target.expert == 2
    return {"alias": item.alias, "positive": bool(target.h), "large": len(set(item.frame.shape_zyx)) > 1
            if item.geo3d is not None else None,
            "F": int(f.sum()), "A": int(item.A.sum()), "K0": int(item.K0.sum()), "U": int(item.U.sum()),
            "omega": int(target.omega.sum()), "W": int(target.W.sum()), "id3": int(id3.sum()),
            "id3_in_F": int((id3 & f).sum()), "id2": int(id2.sum()), "id2_in_F": int((id2 & f).sum()),
            "pieces": len(target.pieces), "pieces_intact_in_F": sum(p["complete_in_F"] for p in target.pieces),
            "F_slices": int(f.any(axis=(1, 2)).sum()), "U_slices": int(item.U.any(axis=(1, 2)).sum()),
            "tiles": len(item.g.tiles), "tiles_touching_U": tiles_touching(item.U, item.tiles),
            "missing_support_in_A": int((item.A & ~target.support).sum())}


def tiles_touching(u, tiles, tile=(16, 48, 48)):
    out = 0
    for o in np.asarray(tiles, np.int64):
        sl = tuple(slice(int(a), int(a + n)) for a, n in zip(o, tile))
        out += bool(u[sl].any())
    return out


def totals(rows):
    keys = ("F", "A", "K0", "U", "W", "id3", "id3_in_F", "id2", "id2_in_F", "pieces", "pieces_intact_in_F",
            "F_slices", "U_slices", "tiles", "tiles_touching_U")
    out = {k: int(sum(r[k] for r in rows)) for k in keys}
    out["cases"] = len(rows)
    out["positive"] = int(sum(r["positive"] for r in rows))
    out["negative"] = out["cases"] - out["positive"]
    return out


def baseline_differences(tot, large=None):
    """Locked counts that the recomputed TRAIN24 totals do not reproduce ({} when all match). A locked count missing
    from ``tot`` is a difference too (measured None). ``large`` (aliases with a large model frame) is compared when
    given (R2 has no model frame and passes None); its entry names the missing and the extra aliases."""
    mapping = {"cases": "cases", "positive": "positive", "negative": "negative", "id3_pieces": "pieces",
               "id3_pieces_intact_in_F": "pieces_intact_in_F", "W_voxels": "W", "id3_voxels": "id3",
               "id3_in_F": "id3_in_F", "id2_voxels": "id2", "id2_in_F": "id2_in_F", "K0_voxels": "K0",
               "U_voxels": "U", "F_voxels": "F", "A_voxels": "A", "F_slices": "F_slices", "U_slices": "U_slices",
               "tiles": "tiles", "tiles_touching_U": "tiles_touching_U"}
    diff = {k: {"locked": BASELINE[k], "measured": tot.get(v)} for k, v in mapping.items()
            if tot.get(v) is None or tot[v] != BASELINE[k]}
    if large is not None and sorted(large) != BASELINE["large"]:
        diff["large"] = {"locked": BASELINE["large"], "measured": sorted(large),
                         "missing": sorted(set(BASELINE["large"]) - set(large)),
                         "extra": sorted(set(large) - set(BASELINE["large"]))}
    return diff


def describe_differences(diff, rows=None, positive=None):
    """Printable rows (item, locked, measured, related aliases) of ``baseline_differences``. ``rows`` are the per-alias
    rows of ``target_row``; ``positive`` the locked positive aliases (for the case and positive/negative counts)."""
    seen = sorted(r["alias"] for r in rows or [])
    pos = sorted(r["alias"] for r in rows or [] if r.get("positive"))
    roster = [f"TR{i:02d}" for i in range(1, 25)]
    out = []
    for key, v in diff.items():
        if key == "large":
            related = f"thiếu {v['missing']} · thừa {v['extra']}"
        elif v["measured"] is None:
            related = "khóa bắt buộc không có trong số đo"
        elif key == "cases":
            related = f"thiếu {sorted(set(roster) - set(seen))} · thừa {sorted(set(seen) - set(roster))}"
        elif key in ("positive", "negative") and positive is not None:
            related = f"dương thiếu {sorted(set(positive) - set(pos))} · dương thừa {sorted(set(pos) - set(positive))}"
        else:
            related = "tổng 24 người, xem bảng từng người"
        out.append({"mục": key, "khóa": v["locked"], "đo": v["measured"], "alias liên quan": related})
    return out


# ---------------------------------------------------------------------------------- K1 backgrounds ----

class K1Backgrounds:
    """EXP041 K1 step 1,000 backgrounds, seed 11, sealed by the EXP041 receipt (read through the mount).

    ``get`` checks: receipt identity (EXP041 code digest), key = digest([K1 parent, 11, case SHA, PRE lock]), the
    stored lock/seed/weights, finite values on the PRE grid, F ⊆ coverage and B = PRE outside the coverage."""

    def __init__(self, home, local, repo):
        from .. import k1r041_base as KB
        from ..k1r041_store import Store

        self.parent = KB.k1_identity(Path(repo), Path(home))
        self.store = Store(Path(home).joinpath(*RUN_041), Path(local), PARENT_041)

    def key(self, item):
        return CM.digest041([self.parent, K1_SEED, item.case.sha256, item.lock])

    def get(self, item, say=None):
        dest = self.store.find(f"background/{item.alias}", self.key(item))
        CM.require(dest is not None, f"{item.alias}: no sealed EXP041 K1 background (seed {K1_SEED}); K1 is not "
                                     "regenerated by R1/R2")
        with np.load(dest / "base.npz", allow_pickle=False) as z:
            CM.require(z["lock"].item() == item.lock and int(z["seed"].item()) == K1_SEED
                       and z["weights"].item() == self.parent["weights_sha256"], f"{item.alias}: K1 base mismatch")
            base, coverage, gpu = np.asarray(z["base"]), np.asarray(z["coverage"]), str(z["gpu"].item())
        f, pre = item.F, item.pre
        CM.require(base.shape == f.shape and coverage.shape == f.shape and coverage.dtype == bool
                   and np.isfinite(base).all() and not (f & ~coverage).any()
                   and np.array_equal(base[~coverage], pre[~coverage]), f"{item.alias}: invalid K1 base or coverage")
        base = base.astype(np.float32)
        rec = {"alias": item.alias, "attempt": dest.name, "gpu": gpu, "key": self.key(item),
               "base_sha256": CM.bytes_sha256(np.ascontiguousarray(base).tobytes()),
               "coverage_sha256": CM.bytes_sha256(np.ascontiguousarray(coverage).tobytes()),
               "out_of_range": int(((base < 0) | (base > 1)).sum())}
        if say:
            say(f"{item.alias} · nền K1 EXP041 đã xác minh (lượt {dest.name[:8]}, tạo trên {gpu})")
        return base, coverage, rec


def r0_source(roster_record, sources):
    """EXP041's source digest of the 24 cases (``k1r041_data.load_cases``): R0 output identities depend on it."""
    from ..msf3d import cohort as CO

    return CM.digest041([roster_record, sources, CO.SOFT_CAVITY_SHA256])


def r0_entry(item, base, coverage):
    """One ``sources`` entry: [export npz SHA, PRE lock, SHA of the float32 base bytes, SHA of the coverage bytes]."""
    return [item.npz_sha256, item.lock, CM.bytes_sha256(np.ascontiguousarray(base, np.float32).tobytes()),
            CM.bytes_sha256(np.ascontiguousarray(coverage, bool).tobytes())]
