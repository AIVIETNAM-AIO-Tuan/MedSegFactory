"""EXP-2026-029 cohort (card §2, §2.1, §8.1.1): the TRAIN roster, the PRE phase (geometry and lock before any POST
read), the POST phase (targets only after the lock verifies), the historical P1/N1 ROI, and a read-only CPU preflight.

Reused, not copied: ``joint_pixel_data._roster`` (split LF / policy hash checks, frozen policy, role overlap, sorted
accepted TRAIN members), ``_arrays`` (the TRAIN export reader: identity, split and file hashes, IDs, binary masks,
POST without ID1), ``load_pilot_data`` (the P1/N1 historical 16 x 48 x 48 patches); ``k1_pre_scenario.split_pre_bundle``
(reads only the PRE keys of a mixed export) and ``make_pre_case``; ``k1_joint_refine_run.check_pilot_arrays`` against
``configs/experiments/EXP-2026-020.json`` ``parent.pilot.reference_array_sha256``; ``text3d_gpu_data.load_bundle``
(K1's soft cavity p, hash-bound to the source export); ``k1_joint_refine_geometry`` (``cell_any`` = ANY8 from source
index 0, ``reference_components`` with 1-3 mm shells, ``cavity_rim``, ``cut``).

Rules (card §2.1-§2.2, contract): aliases TR01..TR24 by sorted member (the member list stays in memory, never in a
record); the PRE phase reads only PRE keys and locks; the POST phase verifies the lock, re-checks that the export is the
locked one (file hash and PRE-array hash), then builds the target: POST IDs 0/2/3 plus ID1 = W = {p >= 0.5} only where
the POST label is 0 and the voxel is valid (valid = A ∩ POST support). A case whose A is not fully covered by POST
support is BLOCKED (MISSING_POST_SUPPORT_IN_DOMAIN); a case without W is BLOCKED (W_NA): no ID1 is never read as "no
cavity". Blocked pairs are counted, never substituted. ``load_pilot_data`` opens every TRAIN export, so the P1/N1 step
runs only once all roster locks exist.

Missing-support policy (``MISSING_SUPPORT_POLICIES``, ``_fill_missing``). The card's rule is ``"block"``: a pair
with A voxels outside the POST support (M = A ∩ ¬support) is BLOCKED. ``"pre_outside_F"`` (researcher, 14/12/2026,
for the TRAIN pilot): the overlaps of M with F, K0, U(K0), the alpha core, any non-background export label and W are
measured on the export's arrays BEFORE anything is written; when all are empty, only the POST image target copy takes
the same patient's PRE values on M (the label already is 0 there and is never rewritten); otherwise the pair is BLOCKED
(MISSING_POST_SUPPORT_CONFLICT) with the overlaps reported. M stays unknown for evaluation (``valid`` = A ∩ support
is unchanged; ``metrics`` excludes M from the scored false-positive counts). The diffusion loss still covers the whole
latent: M is not removed from training. The record keeps the count, the M and fill-value hashes, the overlaps before
the fill and the FILLED_FROM_PRE flag; the cohort lock hashes them.

Choices where the card is not explicit (recorded):
- "label loss in the core" = expert ID2 / ID3 and W voxels inside the alpha = 1 core (and inside K0 = H) that are not
  valid, i.e. that the target cannot supervise or score there;
- K_obs or U(K_obs) outside F is reported (K_OBS_OUTSIDE_F flag), not a block: the card asks for a check and a report
  and forbids widening F from POST;
- ``preflight`` re-derives every PRE geometry in its POST pass and requires the same lock (bounded memory: one case at a
  time), and runs the §8.1.2 format round trip without the VAE on PRE and on the POST target.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .. import k1_joint_refine_geometry as KG
from ..joint_pixel_data import (
    POLICY_SHA256,
    SPLIT_SHA256_LF,
    _arrays,
    _roster,
    load_pilot_data,
)
from ..k1_pre_scenario import (
    PRE_KEYS,
    LockError,
    PreBundleError,
    PreCase,
    file_sha256,
    make_pre_case,
    split_pre_bundle,
    u_of,
)
from . import codec as CODEC
from .conditions import TrainTargets
from .geometry import (
    GEOMETRY_VERSION,
    GeometryError,
    PreGeometry3D,
    build_geometry,
    verify_lock,
)

EXPECTED_TRAIN = 24
EXPECTED_POSITIVES = 7
EXPECTED_PIECES = 14
COVERAGE_MIN_FRACTION = 0.90
W_THRESHOLD = 0.5
CELL = 8
P1_PIECES = (3, 41)
PILOT_PATCH = (16, 48, 48)
SOFT_CAVITY_SHA256 = "76145a026134267e3cdd4c78a0121bd36466645e6ce07b0a0a1d82dbe9ab20c8"
SOFT_CAVITY_DRIVE_PATH = "RHUH-GBM/text3d_gpu_inputs_20261205_r1.zip"
CONFIG_020 = "configs/experiments/EXP-2026-020.json"
FULL = np.ones((3, 3, 3), bool)
_PATIENT = re.compile(r"RHUH-\d+")


class CohortError(ValueError):
    """The roster or a cohort step does not match what the card fixes."""


# ------------------------------------------------------------------------------------------- roster ----

@dataclass(frozen=True)
class Roster:
    """The accepted TRAIN roster: aliases TR01.. by sorted member. ``_members`` is private (never in a record)."""

    aliases: tuple
    hashes: dict
    split_raw_sha256: str
    _members: tuple = field(repr=False)

    def member_of(self, alias):
        if alias not in self.aliases:
            raise CohortError(f"{alias} is not a TRAIN alias")
        return self._members[self.aliases.index(alias)]

    def alias_of(self, member):
        if member not in self._members:
            raise CohortError("The member is not on the accepted TRAIN roster")
        return self.aliases[self._members.index(member)]

    def record(self):
        return {"accepted_train": len(self.aliases), "aliases": list(self.aliases),
                "split_sha256_lf": self.hashes["split_sha256_lf"], "policy_sha256": self.hashes["policy_sha256"],
                "split_raw_sha256": self.split_raw_sha256}


def train_roster(root, *, expected=EXPECTED_TRAIN, split_sha256=SPLIT_SHA256_LF, policy_sha256=POLICY_SHA256):
    """The hash-checked accepted TRAIN roster (``joint_pixel_data._roster``) with aliases TR01..TRnn."""
    root = Path(root)
    members, hashes = _roster(root, split_sha256, policy_sha256)
    if expected is not None and len(members) != int(expected):
        raise CohortError(f"The accepted TRAIN roster has {len(members)} cases, expected {expected}")
    aliases = tuple(f"TR{i:02d}" for i in range(1, len(members) + 1))
    return Roster(aliases=aliases, hashes=dict(hashes), split_raw_sha256=file_sha256(root / "split/split.json"),
                  _members=tuple(members))


# ---------------------------------------------------------------------------------------- PRE phase ----

@dataclass(frozen=True)
class LockedCase:
    """A case after the PRE phase: its PreCase, locked geometry (with model frame) and export identity."""

    alias: str
    pre_case: PreCase = field(repr=False)
    geometry: PreGeometry3D = field(repr=False)
    source: dict = field(default_factory=dict)


def _export_paths(root, member):
    folder = Path(root) / "export_v1" / "train"
    return folder / f"{member}.npz", folder / f"{member}.json"


def pre_case(root, roster, alias, *, frame_params=None):
    """The PRE phase of one case: PRE keys only (``split_pre_bundle``), EXP022 geometry, model frame, lock."""
    member = roster.member_of(alias)
    npz, side = _export_paths(root, member)
    meta = json.loads(side.read_text(encoding="utf-8-sig"))
    expected, split = meta.get("npz_sha256"), meta.get("split_sha256")
    del meta  # nothing else of the sidecar goes further
    if split != roster.hashes["split_sha256_lf"]:
        raise PreBundleError(f"{alias}: the sidecar's split hash differs from the roster's")
    case, source = split_pre_bundle(npz, side, alias=alias, role="train", member=member, expected_sha256=expected)
    geometry = build_geometry(case, **(frame_params or {}))
    return LockedCase(alias=alias, pre_case=case, geometry=geometry, source=dict(source))


def pre_record(locked):
    """The JSON-safe PRE record of a LockedCase (aliases and counts only)."""
    g, rec = locked.geometry, locked.geometry.record
    row = {"alias": locked.alias, "status": g.status, "stop_reasons": list(g.stop_reasons),
           "pre_case_sha256": locked.pre_case.sha256, "export_npz_sha256": locked.source.get("npz_sha256"),
           "lock_sha256": g.lock_sha256, "label_ids": rec["label_ids"], "A_voxels": rec["A_voxels"],
           "H_voxels": rec["H_voxels"], "T_voxels": rec["T_voxels"], "H_components": rec["H_components"],
           "H_outside_A_voxels": rec["H_outside_A_voxels"], "T_outside_A_voxels": rec["T_outside_A_voxels"],
           "laterality": rec.get("laterality")}
    if g.status == "READY":
        k = rec["K"]
        row.update(K={key: k[key] for key in ("components_total", "hard_erosion_erased", "K0_voxels", "K1s_voxels",
                                              "change_band_voxels", "pair_na")},
                   F=rec["F"], containment=rec["containment"], U_voxels=rec["U_voxels"], level=g.level,
                   frame={key: rec["frame"][key] for key in ("shape_zyx", "origin_zyx", "latent_shape_zyx",
                                                            "source_shape_zyx", "bbox_zyx", "pad_low_zyx",
                                                            "pad_high_zyx", "crop_low_zyx", "crop_high_zyx",
                                                            "params")})
    return row


def pre_phase(root, *, roster=None, aliases=None, keep=None, frame_params=None, say=None):
    """The PRE phase over the roster (or ``aliases``): ``{roster, records, locks, locked}``; ``locked`` holds the
    LockedCase of the aliases in ``keep`` (default: all processed; pass a subset to bound memory)."""
    roster = roster or train_roster(root)
    aliases = list(roster.aliases if aliases is None else aliases)
    keep = set(aliases if keep is None else keep)
    records, locks, locked = {}, {}, {}
    for alias in aliases:
        case = pre_case(root, roster, alias, frame_params=frame_params)
        records[alias] = pre_record(case)
        locks[alias] = case.geometry.lock_sha256
        if alias in keep:
            locked[alias] = case
        if say:
            say(f"{alias}: PRE {case.geometry.status} {list(case.geometry.stop_reasons) or ''}")
    return {"roster": roster.record(), "records": records, "locks": locks, "locked": locked}


# ------------------------------------------------------------------------------------- soft cavity ----

class SoftCavity:
    """K1's soft cavity p of the TRAIN cases (``text3d_gpu_data.load_bundle``), bound by export SHA-256."""

    def __init__(self, bundle, root, *, expected_sha256=SOFT_CAVITY_SHA256, policy_sha256=POLICY_SHA256):
        if bundle.sha256 != expected_sha256:
            raise CohortError("The soft-cavity bundle is not the pinned one")
        meta = bundle.metadata
        if meta.get("policy_sha256") != policy_sha256 or meta.get("split_sha256") != file_sha256(
                Path(root) / "split/split.json"):
            raise CohortError("The soft-cavity bundle's split or policy differs from the roster's")
        self.bundle = bundle
        self.by_sha = {source["npz_sha256"]: alias for alias, source in meta["source_exports"].items()}

    def w(self, npz_sha256, shape):
        """``(W bool or None, record)`` for the export hashing to ``npz_sha256``."""
        alias = self.by_sha.get(npz_sha256)
        if alias is None:
            return None, {"status": "NA", "reason": "EXPORT_NOT_IN_SOFT_CAVITY_BUNDLE"}
        p = self.bundle.p(alias)
        if p.shape != tuple(shape):
            raise CohortError("The soft cavity p is not on the export's frame")
        return p >= W_THRESHOLD, {"status": "OK", "p_array_sha256": self.bundle.metadata["references"][alias][
            "array_sha256"], "p_positive_voxels": int((p > 0).sum()), "bundle_sha256": self.bundle.sha256}


def load_soft_cavity(path, root, *, expected_sha256=SOFT_CAVITY_SHA256):
    """A SoftCavity from the bundle ZIP at ``path`` (hash-checked before it is opened)."""
    from ..text3d_gpu_data import load_bundle

    if file_sha256(path) != expected_sha256:
        raise CohortError("The soft-cavity bundle does not hash to the pinned SHA-256")
    return SoftCavity(load_bundle(path), root)


# --------------------------------------------------------------------------------------- POST phase ----

def _count(mask):
    return int(np.count_nonzero(mask))


def _missing_support(missing, a, geo, id2, id3, w):
    """Where the A voxels without POST support lie (for the cohort decision the card asks for; reported, not used):
    inside F / the alpha = 1 core / K0 / U(K0), on expert ID2 / ID3 / W, by depth inside A (distance in mm to the
    nearest voxel outside A, unit spacing), and as 26-connected components."""
    if not missing.any():
        return {"voxels": 0}
    depth = ndimage.distance_transform_edt(a)
    parts, n = ndimage.label(missing, structure=FULL)
    sizes = np.bincount(parts.ravel(), minlength=n + 1)[1:]
    return {"voxels": _count(missing), "in_F": _count(missing & geo["F"]),
            "in_alpha_core": _count(missing & (geo["alpha"] >= 1.0)), "in_K0": _count(missing & geo["K0"]),
            "in_U_K0": _count(missing & geo["U_K0"]), "on_ID2": _count(missing & id2), "on_ID3": _count(missing & id3),
            "on_W": None if w is None else _count(missing & w),
            "depth_le_1mm": _count(missing & (depth <= 1)), "depth_le_2mm": _count(missing & (depth <= 2)),
            "depth_gt_5mm": _count(missing & (depth > 5)), "depth_max_mm": round(float(depth[missing].max()), 3),
            "components": int(n), "largest_component": int(sizes.max())}


MISSING_SUPPORT_POLICIES = ("block", "pre_outside_F")


def check_missing_support_policy(policy):
    if policy not in MISSING_SUPPORT_POLICIES:
        raise CohortError(f"Unknown missing-support policy {policy!r}; allowed: {MISSING_SUPPORT_POLICIES}")
    return policy


def _fill_missing(missing, label, w, geo, policy):
    """The decision on M = A ∩ ¬POST support, measured on the export's label and W BEFORE anything is written.
    ``pre_outside_F`` fills only when M touches none of F, K0, U(K0), the alpha core, a non-background label or W
    (a W that is not available counts as touching: it cannot be checked); otherwise the pair is BLOCKED with the
    overlaps reported and no label is erased. ``block`` blocks every pair with a non-empty M. M stays unknown for
    evaluation (``valid`` = A ∩ POST support is unchanged); training still sees the whole latent (no loss mask)."""
    overlap = {"F": missing & geo["F"], "K0": missing & geo["K0"], "U_K0": missing & geo["U_K0"],
               "alpha_core": missing & (geo["alpha"] >= 1.0), "label_nonzero": missing & (label != 0),
               "W": None if w is None else missing & w}
    before = {name: None if m is None else _count(m) for name, m in overlap.items()}
    out = {"policy": policy, "missing_voxels": _count(missing),
           "missing_sha256": hashlib.sha256(np.packbits(missing, axis=None).tobytes()).hexdigest(),
           "overlap_before_fill": before, "conflicts": [], "filled": 0, "filled_values_sha256": None}
    if not missing.any():
        return {**out, "status": "NONE", "reason": None}
    if policy != "pre_outside_F":
        return {**out, "status": "BLOCKED", "reason": "MISSING_POST_SUPPORT_IN_DOMAIN"}
    conflicts = sorted(name for name, n in before.items() if n is None or n > 0)
    if conflicts:
        return {**out, "status": "BLOCKED", "reason": "MISSING_POST_SUPPORT_CONFLICT", "conflicts": conflicts}
    return {**out, "status": "FILLED", "reason": None, "filled": _count(missing)}


def post_case(root, roster, locked, soft, *, missing_support="block"):
    """The TRAIN targets of one LockedCase, opened only after its lock verifies (module docstring;
    ``missing_support`` is one of ``MISSING_SUPPORT_POLICIES``)."""
    if type(locked) is not LockedCase:
        raise TypeError("post_case takes a LockedCase")
    check_missing_support_policy(missing_support)
    lock = verify_lock(locked.geometry)  # before any POST byte is read
    member = roster.member_of(locked.alias)
    arrays, source = _arrays(Path(root), member, roster.hashes["split_sha256_lf"])
    if source["source_sha256"] != locked.source.get("npz_sha256"):
        raise LockError(f"{locked.alias}: the export changed after the lock")
    again = make_pre_case(locked.alias, "train", {name: arrays[name] for name in PRE_KEYS})
    if again.sha256 != locked.pre_case.sha256:
        raise LockError(f"{locked.alias}: the export's PRE arrays differ from the locked PreCase")
    del again
    label = np.asarray(arrays["label"], np.uint8)
    post = np.asarray(arrays["post_image"], np.float32)
    support = np.asarray(arrays["post_support"], bool)
    del arrays
    a = np.asarray(locked.pre_case.pre_foreground, bool)
    geo = locked.geometry.arrays
    f, k0, core = geo["F"], geo["K0"], geo["alpha"] >= 1.0
    covered = locked.geometry.frame.covered_source()
    valid = a & support
    missing = a & ~support
    reasons, flags = [], []
    if soft is None:
        w, w_record = None, {"status": "NA", "reason": "the soft-cavity bundle is not available"}
    else:
        w, w_record = soft.w(locked.source["npz_sha256"], label.shape)
    if w is None:
        reasons.append("W_NA")
    id2, id3 = label == 2, label == 3  # the export's label, never rewritten here
    fill = _fill_missing(missing, label, w, geo, missing_support)
    if fill["status"] == "FILLED":
        pre_image = np.asarray(locked.pre_case.pre_image, np.float32)
        post = post.copy()  # only the image target copy changes; the label already is 0 on M (checked)
        post[missing] = pre_image[missing]
        fill["filled_values_sha256"] = hashlib.sha256(np.ascontiguousarray(pre_image[missing]).tobytes()).hexdigest()
        flags.append("FILLED_FROM_PRE")
    elif fill["status"] != "NONE":
        reasons.append(fill["reason"])
    filled = fill["filled"]
    target = label.copy()
    if w is not None:
        target[w & (label == 0) & valid] = 1
        k_obs = KG.cell_any(w, CELL)[1] & a
        u_obs = u_of(k_obs, a)
        w_record.update(W_voxels=_count(w), W_in_F=_count(w & f), W_outside_A=_count(w & ~a),
                        W_outside_valid=_count(w & ~valid), W_on_expert_label=_count(w & (label != 0)),
                        ID1_target_voxels=_count(target == 1), K_obs_voxels=_count(k_obs),
                        K_obs_outside_F=_count(k_obs & ~f), U_K_obs_outside_F=_count(u_obs & ~f),
                        W_in_A_outside_K_obs=_count(w & a & ~k_obs), K_obs_empty=not k_obs.any())
        if w_record["K_obs_outside_F"] or w_record["U_K_obs_outside_F"]:
            flags.append("K_OBS_OUTSIDE_F")
    else:
        k_obs = np.zeros(label.shape, bool)
    pieces, n = ndimage.label(id3, structure=FULL)
    sizes = np.bincount(pieces.ravel(), minlength=n + 1)[1:]
    in_f = np.bincount(pieces[f].ravel(), minlength=n + 1)[1:]
    record = {
        "alias": locked.alias, "lock_sha256": lock, "status": "READY" if not reasons else "BLOCKED",
        "reasons": reasons, "flags": flags, "export_npz_sha256": source["source_sha256"],
        "h_obs": int(id3.any()), "positive": bool(id3.any()), "level": locked.geometry.level,
        "A_voxels": _count(a), "A_without_post_support": _count(missing), "valid_voxels": _count(valid),
        "missing_support_policy": missing_support, "filled_from_pre": filled, "missing_fill": fill,
        "ID2": {"voxels": _count(id2), "in_F": _count(id2 & f), "outside_A": _count(id2 & ~a),
                "outside_valid": _count(id2 & ~valid), "outside_model_grid": _count(id2 & ~covered)},
        "ID3": {"voxels": _count(id3), "in_F": _count(id3 & f), "outside_F": _count(id3 & ~f),
                "outside_A": _count(id3 & ~a), "outside_valid": _count(id3 & ~valid),
                "outside_model_grid": _count(id3 & ~covered)},
        "pieces": {"count": int(n), "voxels": sorted(int(v) for v in sizes),
                   "intact_in_F": int(((in_f == sizes) & (sizes > 0)).sum()), "with_voxels_outside_F": int(
                       (in_f < sizes).sum())},
        "label_loss_in_core": {name: {"ID2_invalid": _count(id2 & region & ~valid),
                                      "ID3_invalid": _count(id3 & region & ~valid),
                                      "W_invalid": None if w is None else _count(w & region & ~valid)}
                               for name, region in (("alpha_core", core), ("K0", k0))},
        "post_image_nonzero_outside_model_grid": _count((post != 0) & ~covered),
        "missing_support": _missing_support(missing, a, geo, id2, id3, w),
        "W": w_record}
    return TrainTargets(alias=locked.alias, lock_sha256=lock, status=record["status"], reasons=tuple(reasons),
                        post_label=_ro(label), target_ids=_ro(target), post_image=_ro(post), valid=_ro(valid),
                        w=_ro(np.zeros(label.shape, bool) if w is None else w), k_obs=_ro(k_obs),
                        h_obs=record["h_obs"], record=record)


def _ro(array):
    array = np.asarray(array)
    array.setflags(write=False)
    return array


def coverage_gates(records, *, expected_positives=EXPECTED_POSITIVES, expected_pieces=EXPECTED_PIECES):
    """Card §8.1.1 over the TRAIN POST records: >= 90% of the pooled ID3 voxels in F, every positive case with >= 1 ID3
    voxel in F; the positive and piece counts against the card's; blocked cases counted by reason."""
    records = list(records)
    id3 = sum(r["ID3"]["voxels"] for r in records)
    in_f = sum(r["ID3"]["in_F"] for r in records)
    positives = [r for r in records if r["positive"]]
    without = [r["alias"] for r in positives if r["ID3"]["in_F"] == 0]
    fraction = in_f / id3 if id3 else None
    pieces = sum(r["pieces"]["count"] for r in records)
    gates = {"ID3_in_F_fraction": {"pass": fraction is not None and fraction >= COVERAGE_MIN_FRACTION,
                                   "value": fraction, "ID3_in_F": in_f, "ID3_total": id3,
                                   "minimum": COVERAGE_MIN_FRACTION},
             "every_positive_has_ID3_in_F": {"pass": bool(positives) and not without,
                                             "positives": len(positives), "without_ID3_in_F": without}}
    reasons = {}
    for r in records:
        for reason in r["reasons"]:
            reasons.setdefault(reason, []).append(r["alias"])
    return {"gates": gates, "decision": "PASS" if all(g["pass"] for g in gates.values()) else "STOP_EXPANSION",
            "counts": {"cases": len(records), "positives": len(positives), "positives_expected": expected_positives,
                       "pieces": pieces, "pieces_expected": expected_pieces,
                       "match": len(positives) == expected_positives and pieces == expected_pieces},
            "ID3_outside_F": sum(r["ID3"]["outside_F"] for r in records),
            "ID3_outside_A": sum(r["ID3"]["outside_A"] for r in records),
            "ID3_outside_valid": sum(r["ID3"]["outside_valid"] for r in records),
            "blocked": {reason: sorted(aliases) for reason, aliases in sorted(reasons.items())},
            "ready": sorted(r["alias"] for r in records if r["status"] == "READY")}


# -------------------------------------------------------------------------------------------- pilot ----

def _reference_arrays(reference_array_sha256):
    if reference_array_sha256 is not None:
        return reference_array_sha256
    path = Path(__file__).resolve().parents[2] / CONFIG_020
    return json.loads(path.read_text(encoding="utf-8-sig"))["parent"]["pilot"]["reference_array_sha256"]


def pilot_phase(root, roster, locks, soft, *, cases=None, reference_array_sha256=None, frame_params=None,
                missing_support="block"):
    """The historical P1/N1 patches (``load_pilot_data``), their EXP020 array hashes, their ROI on the model frame
    (index and physical mapping), the reference ID3 components with 1-3 mm shells, the 3- and 41-voxel P1 pieces by
    voxel count, and the cavity ROI (W ∩ ROI ∩ valid) and rim (``cavity_rim``). Needs every roster lock first.

    Returns ``{"record": JSON-safe, "cases": {"P1": {...}, "N1": {...}}}``; the in-memory case entries hold the
    private start, the arrays and the LockedCase / TrainTargets; the record holds no start and no member."""
    from ..k1_joint_refine_run import check_pilot_arrays

    if set(locks) != set(roster.aliases) or any(not v for v in locks.values()):
        raise LockError("load_pilot_data opens every TRAIN export: every roster case must be locked first")
    cases = dict(cases or {})
    data = load_pilot_data(Path(root), patch_shape=PILOT_PATCH, expected_split_sha256=roster.hashes["split_sha256_lf"],
                           expected_policy_sha256=roster.hashes["policy_sha256"])
    patches = {patch["alias"]: patch for patch in data["patches"]}
    selected = {row["alias"]: row for row in data["provenance"]["selected"]}
    reference = _reference_arrays(reference_array_sha256)
    differ = {alias: check_pilot_arrays(patches[alias], reference) for alias in ("P1", "N1")}
    spacing = (1.0, 1.0, 1.0)
    record = {"identity_check": {alias: ("PASS" if not differ[alias] else "FAIL") for alias in differ},
              "identity_differences": {alias: [name.split(" ", 1)[1] for name in names] for alias, names in
                                       differ.items()},
              "reference": CONFIG_020 + " parent.pilot.reference_array_sha256", "cases": {}}
    out = {"record": record, "cases": {}}
    for alias in ("P1", "N1"):
        start = [int(v) for v in selected[alias]["start_zyx"]]
        shape = [int(v) for v in selected[alias]["patch_shape_zyx"]]
        tr = roster.alias_of(selected[alias]["member"])
        if tr in cases:
            locked, targets = cases[tr]
        else:
            locked = pre_case(root, roster, tr, frame_params=frame_params)
            if locked.geometry.lock_sha256 != locks[tr]:
                raise LockError(f"{alias}: the re-derived lock differs from the PRE phase's")
            targets = post_case(root, roster, locked, soft, missing_support=missing_support)
        if locked.geometry.lock_sha256 != locks[tr] or targets.lock_sha256 != locks[tr]:
            raise LockError(f"{alias}: the case was not opened under the PRE phase's lock")
        patch = patches[alias]
        frame = locked.geometry.frame
        try:
            anchor = np.asarray(patch["patch_affine"])[:3, 3]
            roi, roi_error = frame.roi_to_model(start, shape, world_start_ras=anchor), None
        except GeometryError as error:
            roi, roi_error = None, str(error)
        alpha = np.asarray(KG.cut(locked.geometry.arrays["alpha"], start, shape), np.float32)
        valid = np.asarray(KG.cut(targets.valid, start, shape), bool)
        label = np.asarray(patch["label"])
        rows, masks, shells = KG.reference_components(label, targets.post_label, start, alpha, valid, patch["post"],
                                                      spacing)
        found = {size: [i for i, row in enumerate(rows) if row["voxels"] == size] for size in P1_PIECES}
        w_ok = targets.record["W"]["status"] == "OK"
        cavity, rim = (KG.cavity_rim(targets.w, valid, label, start, shape, spacing) if w_ok else (None, None))
        entry = {"tr_alias": tr, "roi_shape_zyx": shape, "h_obs": targets.h_obs, "status": targets.status,
                 "roi_on_model_grid": roi is not None, "roi_error": roi_error,
                 "roi_index_world_max_error": None if roi is None else roi["index_world_max_error"],
                 "roi_patch_affine_max_error": None if roi is None else roi["anchor_max_error"],
                 "valid_matches_patch": bool(np.array_equal(valid, np.asarray(patch["valid"], bool))),
                 "roi_ID3_voxels": _count(label == 3), "components": [
                     {key: row[key] for key in ("voxels", "complete", "in_alpha_core", "fraction_in_F", "shell_voxels",
                                                "post_contrast", "eligible", "not_eligible_because",
                                                "in_plane_thickness_mm")} for row in rows],
                 "piece_sizes_in_roi": sorted(row["voxels"] for row in rows),
                 "pieces_3_and_41_found": {str(size): len(idx) == 1 for size, idx in found.items()},
                 "cavity_roi_voxels": None if cavity is None else _count(cavity),
                 "rim_voxels": None if rim is None else _count(rim),
                 "whole_volume_negative": None if alias != "N1" else not targets.h_obs}
        record["cases"][alias] = entry
        out["cases"][alias] = {"tr_alias": tr, "start_zyx": start, "shape_zyx": shape, "roi_model": roi,
                               "patch": patch, "locked": locked, "targets": targets, "components": rows,
                               "component_masks": masks, "shells": shells, "pieces_by_size": found,
                               "cavity": cavity, "rim": rim}
    return out


def post_phase(root, locked, bundle, *, roster=None, all_locks=None, pilot=True, reference_array_sha256=None,
               frame_params=None, missing_support="block"):
    """The POST phase for the LockedCases in ``locked`` (every lock verified first): ``{targets, records, coverage,
    pilot}``. ``bundle`` is a ``SoftCavity``, a ``text3d_gpu_data.Bundle``, a path to the pinned ZIP, or None (W NA:
    every case BLOCKED with W_NA). The P1/N1 step runs when every roster alias has a lock (``all_locks`` or
    ``locked``)."""
    roster = roster or train_roster(root)
    for case in locked.values():
        verify_lock(case.geometry)
    if bundle is None or isinstance(bundle, SoftCavity):
        soft = bundle
    elif isinstance(bundle, (str, Path)):
        soft = load_soft_cavity(bundle, root)
    else:
        soft = SoftCavity(bundle, root)
    targets = {alias: post_case(root, roster, case, soft, missing_support=missing_support)
               for alias, case in locked.items()}
    records = {alias: t.record for alias, t in targets.items()}
    full = set(records) == set(roster.aliases)
    coverage = coverage_gates(records.values()) if full else {"status": "PARTIAL", "cases": sorted(records)}
    locks = dict(all_locks or {alias: case.geometry.lock_sha256 for alias, case in locked.items()})
    if pilot and set(locks) == set(roster.aliases):
        pilot_out = pilot_phase(root, roster, locks, soft, cases={a: (locked[a], targets[a]) for a in targets},
                                reference_array_sha256=reference_array_sha256, frame_params=frame_params,
                                missing_support=missing_support)
    else:
        pilot_out = {"record": {"status": "NA", "reason": "P1/N1 need every roster lock (load_pilot_data opens all"
                                                          " TRAIN exports)"}, "cases": {}}
    return {"targets": targets, "records": records, "coverage": coverage, "pilot": pilot_out}


def cohort_lock(pre, post):
    """The cohort lock record (aliases and hashes only; the keys ``run.check_cohort`` reads) from the ``pre_phase``
    and ``post_phase`` outputs of the whole roster. ``counts`` are the TRAINABLE (READY) pairs: a BLOCKED pair is
    counted under ``blocked`` and never substituted, so blocked pairs make ``train_cases`` differ from the frozen
    expectation and the runner stops for a cohort review (card §2.2: report the loss, ask before training).
    ``pre_lock_before_post`` is True only when every POST record carries its case's PRE lock."""
    roster, locks, records = pre["roster"], pre["locks"], post["records"]
    aliases = list(roster["aliases"])
    if set(locks) != set(aliases) or set(records) != set(aliases):
        raise CohortError("The cohort lock needs a PRE lock and a POST record for every roster alias")
    pilot = post["pilot"]["record"]
    if pilot.get("identity_check") != {"P1": "PASS", "N1": "PASS"}:
        raise CohortError(f"P1/N1 identity against EXP020 is not PASS: {pilot.get('identity_check')}")
    policies = sorted({r.get("missing_support_policy", "block") for r in records.values()})
    if len(policies) != 1:
        raise CohortError(f"The POST records were built under different missing-support policies: {policies}")
    ready = [r for a, r in sorted(records.items()) if r["status"] == "READY"]
    blocked = {}
    for alias, r in sorted(records.items()):
        for reason in r["reasons"]:
            blocked.setdefault(reason, []).append(alias)
    counts = {"roster_cases": len(aliases), "train_cases": len(ready),
              "positive_cases": sum(r["positive"] for r in ready),
              "negative_cases": sum(not r["positive"] for r in ready),
              "pieces": sum(r["pieces"]["count"] for r in ready),
              "blocked_cases": len(aliases) - len(ready),
              "roster_positive_cases": sum(r["positive"] for r in records.values()),
              "roster_pieces": sum(r["pieces"]["count"] for r in records.values())}
    body = {"split_sha256_lf": roster["split_sha256_lf"], "policy_sha256": roster["policy_sha256"],
            "split_raw_sha256": roster["split_raw_sha256"], "roles": ["train"], "aliases": aliases,
            "pre_locks": {a: locks[a] for a in aliases},
            "post_exports": {a: records[a]["export_npz_sha256"] for a in aliases},
            "soft_cavity": {a: records[a]["W"].get("p_array_sha256") for a in aliases},
            "ready": [r["alias"] for r in ready], "blocked": blocked, "counts": counts,
            "pilot": {name: case["tr_alias"] for name, case in pilot["cases"].items()},
            "pilot_status": {name: case["status"] for name, case in pilot["cases"].items()},
            "pre_lock_before_post": all(records[a]["lock_sha256"] == locks[a] for a in aliases),
            "missing_support_policy": policies[0],
            "filled_from_pre": {a: records[a].get("filled_from_pre", 0) for a in aliases
                                if records[a].get("filled_from_pre", 0)},
            "missing_fill": {a: {k: records[a]["missing_fill"][k] for k in ("status", "missing_voxels",
                                                                           "missing_sha256", "filled_values_sha256",
                                                                           "conflicts")}
                             for a in aliases if records[a].get("missing_fill", {}).get("missing_voxels")},
            "geometry_version": GEOMETRY_VERSION, "codec_sha256": CODEC.CODEC_SHA256}
    text = _no_patient_ids(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return {**body, "lock_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


# ---------------------------------------------------------------------------------------- preflight ----

def _no_patient_ids(text):
    if _PATIENT.search(text):
        raise CohortError("A patient ID reached a record; nothing written")
    return text


def _write_once(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    path, n = folder / name, 2
    while path.exists():
        path = folder / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    path.write_text(_no_patient_ids(json.dumps(value, indent=1, sort_keys=True, allow_nan=False)), encoding="utf-8")
    return path


def _frame_summary(pre_records):
    ready = {alias: r for alias, r in pre_records.items() if r["status"] == "READY"}
    shapes = {alias: r["frame"]["shape_zyx"] for alias, r in ready.items()}
    by_axis = {}
    for axis, name in enumerate("ZYX"):
        sizes = sorted({s[axis] for s in shapes.values()})
        by_axis[name] = {str(size): sum(s[axis] == size for s in shapes.values()) for size in sizes}
    volume = {alias: int(np.prod(s)) for alias, s in shapes.items()}
    largest = max(volume, key=lambda a: (volume[a], a)) if volume else None
    smallest = min(volume, key=lambda a: (volume[a], a)) if volume else None
    distinct = sorted({tuple(s) for s in shapes.values()})
    return {"shapes_zyx": shapes, "size_counts_by_axis": by_axis,
            "distinct_shapes": {"x".join(map(str, s)): sum(tuple(v) == s for v in shapes.values()) for s in distinct},
            "all_192_cubed": sum(tuple(s) == (192, 192, 192) for s in shapes.values()),
            "largest": {"alias": largest, "shape_zyx": shapes.get(largest), "voxels": volume.get(largest)},
            "smallest": {"alias": smallest, "shape_zyx": shapes.get(smallest), "voxels": volume.get(smallest)},
            "latent_tokens_d0_max": max((int(np.prod([n // 8 for n in s])) for s in shapes.values()), default=None),
            "padded_cases": sorted(a for a, r in ready.items() if any(r["frame"]["pad_low_zyx"] + r["frame"][
                "pad_high_zyx"])),
            "cropped_cases": sorted(a for a, r in ready.items() if any(r["frame"]["crop_low_zyx"] + r["frame"][
                "crop_high_zyx"]))}


def _pooled_missing(post_records):
    rows = [r["missing_support"] for r in post_records.values()]
    keys = ("voxels", "in_F", "in_alpha_core", "in_K0", "in_U_K0", "on_ID2", "on_ID3", "on_W", "depth_le_1mm",
            "depth_le_2mm", "depth_gt_5mm")
    out = {key: sum(row.get(key) or 0 for row in rows) for key in keys}
    out["A_voxels"] = sum(r["A_voxels"] for r in post_records.values())
    out["cases_with_missing"] = sum(row["voxels"] > 0 for row in rows)
    out["cases_with_missing_in_F"] = sum((row.get("in_F") or 0) > 0 for row in rows)
    out["cases_with_missing_in_K0"] = sum((row.get("in_K0") or 0) > 0 for row in rows)
    out["cases_with_missing_deeper_than_5mm"] = sum((row.get("depth_gt_5mm") or 0) > 0 for row in rows)
    out["depth_max_mm"] = max((row.get("depth_max_mm") or 0 for row in rows), default=0)
    return out


def _exp022_comparison(pre_records, post_records, exp022_summary):
    ready = [r for r in pre_records.values() if r["status"] == "READY"]
    observed = {"H_components": sum(r["H_components"] for r in pre_records.values()),
                "H_outside_A_voxels": sum(r["H_outside_A_voxels"] for r in pre_records.values()),
                "T_outside_A_voxels": sum(r["T_outside_A_voxels"] for r in pre_records.values()),
                "T_outside_A_cases": sum(r["T_outside_A_voxels"] > 0 for r in pre_records.values()),
                "hard_erosion_erased_components": sum(r["K"]["hard_erosion_erased"] for r in ready),
                "hard_erosion_cases": sum(r["K"]["hard_erosion_erased"] > 0 for r in ready),
                "change_band_ge_50_cases": sum(r["K"]["pair_na"] is None for r in ready),
                "ID3_in_F": sum(r["ID3"]["in_F"] for r in post_records.values()),
                "ID3_total": sum(r["ID3"]["voxels"] for r in post_records.values()),
                "positives_with_ID3_in_F": sum(r["positive"] and r["ID3"]["in_F"] > 0 for r in post_records.values()),
                "positives": sum(r["positive"] for r in post_records.values()),
                "F_gain_min": min((r["F"]["F_gain_over_old"] for r in ready), default=None),
                "F_gain_max": max((r["F"]["F_gain_over_old"] for r in ready), default=None)}
    from ..k1_pre_scenario import CARD_PRE_F_QC_20261212 as CARD

    out = {"card_numbers": {key: {"card": CARD[key], "observed": value, "match": CARD[key] == value}
                            for key, value in observed.items()}}
    w_rows = [r["W"] for r in post_records.values() if r["W"]["status"] == "OK"]
    keys = ("W_voxels", "W_in_F", "W_outside_A", "K_obs_voxels", "K_obs_outside_F", "U_K_obs_outside_F",
            "W_in_A_outside_K_obs")
    out["W_totals"] = {key: sum(w[key] for w in w_rows) for key in keys} if w_rows else None
    if exp022_summary is not None:
        old = {row["alias"]: row for row in exp022_summary["cases"]}
        out["pre_case_sha256_match"] = sum(old.get(a, {}).get("pre_bundle_sha256") == r["pre_case_sha256"]
                                           for a, r in pre_records.items())
        if w_rows and exp022_summary.get("W_coverage_C22_04", {}).get("cases"):
            ref = exp022_summary["W_coverage_C22_04"]
            out["W_totals_match_exp022"] = {key: ref.get(key) == out["W_totals"][key] for key in keys}
    return out


def preflight(root, out_dir, *, bundle_path=None, exp022_summary_path=None, run_codecs=True, say=print,
              roster=None, soft=None, frame_params=None, reference_array_sha256=None, missing_support="block"):
    """The read-only CPU preflight on the accepted TRAIN exports (card §8.1.1, §8.1.2 format part): PRE pass (locks),
    soft cavity, POST pass (re-derived locks must match; targets; coverage; format round trips), P1/N1. Writes one
    JSON summary (aliases only) to ``out_dir`` and returns it. ``roster``, ``soft``, ``frame_params`` and
    ``reference_array_sha256`` are injection points for fixtures; the real run leaves them at their defaults."""
    started = time.perf_counter()
    root, out_dir = Path(root), Path(out_dir)
    roster = roster or train_roster(root)
    pre_records, locks = {}, {}
    for alias in roster.aliases:
        case = pre_case(root, roster, alias, frame_params=frame_params)
        pre_records[alias] = pre_record(case)
        locks[alias] = case.geometry.lock_sha256
        say(f"{alias}: PRE {case.geometry.status} frame "
            f"{pre_records[alias].get('frame', {}).get('shape_zyx')}")
        del case
    soft_status = {"status": "NA", "reason": "no bundle path given"}
    if soft is not None:
        soft_status = {"status": "OK", "sha256": soft.bundle.sha256, "cases": len(soft.by_sha), "injected": True}
    elif bundle_path is not None:
        bundle_path = Path(bundle_path)
        if not bundle_path.is_file():
            soft_status = {"status": "NA", "reason": "the bundle is not on this machine"}
        elif file_sha256(bundle_path) != SOFT_CAVITY_SHA256:
            soft_status = {"status": "NA", "reason": "the file does not hash to the pinned SHA-256"}
        else:
            soft = load_soft_cavity(bundle_path, root)
            soft_status = {"status": "OK", "sha256": SOFT_CAVITY_SHA256, "cases": len(soft.by_sha)}
    say(f"soft cavity: {soft_status['status']}")
    post_records, round_trips = {}, {}
    for alias in roster.aliases:
        case = pre_case(root, roster, alias, frame_params=frame_params)
        if case.geometry.lock_sha256 != locks[alias]:
            raise LockError(f"{alias}: the re-derived PRE lock differs from the PRE pass")
        if case.geometry.status != "READY":
            continue
        targets = post_case(root, roster, case, soft, missing_support=missing_support)
        post_records[alias] = targets.record
        if run_codecs:
            frame = case.geometry.frame
            rows = {}
            for codec in CODEC.CODEC_RULES:
                rows[f"POST_target_{codec}"] = CODEC.format_round_trip(targets.post_image, targets.target_ids, frame,
                                                                       codec)
                rows[f"PRE_{codec}"] = CODEC.format_round_trip(case.pre_case.pre_image, case.pre_case.pre_label, frame,
                                                               codec)
            round_trips[alias] = rows
        say(f"{alias}: POST {targets.status} {list(targets.reasons) or ''} A-without-support "
            f"{targets.record['A_without_post_support']} ID3 {targets.record['ID3']['voxels']}")
        del case, targets
    coverage = coverage_gates(post_records.values())
    say("P1/N1 ...")
    pilot = pilot_phase(root, roster, locks, soft, frame_params=frame_params,
                        reference_array_sha256=reference_array_sha256, missing_support=missing_support)["record"]
    exp022 = None
    if exp022_summary_path is not None and Path(exp022_summary_path).is_file():
        exp022 = json.loads(Path(exp022_summary_path).read_text(encoding="utf-8"))
    codec_summary = None
    if run_codecs:
        names = sorted({name for rows in round_trips.values() for name in rows})
        codec_summary = {name: {"pass": sum(rows[name]["pass"] for rows in round_trips.values()),
                                "cases": len(round_trips),
                                "max_image_error": max(rows[name]["image_max_error_covered"]
                                                       for rows in round_trips.values()),
                                "label_voxels_outside_model_grid": sum(rows[name]["label_voxels_outside_model_grid"]
                                                                       for rows in round_trips.values()),
                                "image_voxels_outside_model_grid": sum(rows[name]["image_voxels_outside_model_grid"]
                                                                       for rows in round_trips.values()),
                                "id_mismatch_voxels": sum(rows[name]["id_mismatch_voxels"]
                                                          for rows in round_trips.values())} for name in names}
    summary = {"card": "EXP-2026-029", "kind": "read-only CPU preflight of the data path (no model, no VAE, no GPU)",
               "roster": roster.record(), "soft_cavity": soft_status, "missing_support_policy": missing_support,
               "filled_from_pre": {a: r["filled_from_pre"] for a, r in post_records.items() if r["filled_from_pre"]}, "frames": _frame_summary(pre_records),
               "pre_cases_ready": sum(r["status"] == "READY" for r in pre_records.values()),
               "pre_stop_reasons": sorted({x for r in pre_records.values() for x in r["stop_reasons"]}),
               "A_without_post_support": {a: r["A_without_post_support"] for a, r in post_records.items()},
               "missing_support_by_case": {a: r["missing_support"] for a, r in post_records.items()},
               "missing_support_pooled": _pooled_missing(post_records),
               "coverage": coverage,
               "label_loss_in_core": {a: r["label_loss_in_core"] for a, r in post_records.items()},
               "ID3_by_case": {a: r["ID3"] for a, r in post_records.items() if r["positive"]},
               "pieces_by_case": {a: r["pieces"] for a, r in post_records.items() if r["positive"]},
               "W_by_case": {a: r["W"] for a, r in post_records.items()},
               "flags": {a: r["flags"] for a, r in post_records.items() if r["flags"]},
               "pilot": pilot, "format_round_trip": codec_summary, "format_round_trip_by_case": round_trips,
               "comparison": _exp022_comparison(pre_records, post_records, exp022),
               "pre_records": pre_records, "post_records": post_records,
               "codec_sha256": CODEC.CODEC_SHA256, "image_codec_sha256": CODEC.IMAGE_CODEC_SHA256,
               "seconds": round(time.perf_counter() - started, 1)}
    path = _write_once(out_dir, "exp029_data_preflight_summary.json", summary)
    summary["written"] = path.name
    return summary
