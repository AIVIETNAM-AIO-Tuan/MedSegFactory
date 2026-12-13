"""EXP-2026-023 C1-C2 (card ``experiments/registry/EXP-2026-023.md``): a donor bank that cannot leak the query.
CPU only. No encoder, no latent pooling, no adapter and nothing fitted: feature vectors enter ``aggregate`` as given.

Order of every query (C1.1): ``eligible_donors`` removes the query's whole patient group (every alias, visit,
derivative, hashed study UID and content fingerprint) **before** anything is computed over the bank: the key
standardisation, the ranking, the slot normalisation, the global mean and the cache keys all receive the eligible
list only. A roster entry of another group that shares an alias, a study hash or a content hash with the query or
with another entry is an unresolved duplicate: ``Blocked``. A group may hold one roster entry (the pair locked in the
manifest). The query side is PRE-only: ``PreCase.from_export`` reads ``PRE_KEYS`` and nothing else, the query identity
carries PRE content hashes only, and ``query_hash`` refuses any POST field, so the query's POST can change, vanish or
be unreadable without changing the prior, the ranking, the weights or the cache keys.

- QC: ``Donor.qc`` is ``pass``, ``fail`` or ``pending`` and defaults to ``pending`` (a donor whose QC was never
  checked); only an explicit ``pass`` is eligible, the others are audited as ``QC_PENDING`` / ``QC_FAIL``.
- ``retrieval_key`` (C2.5): the H centroid in RAS mm, per axis, from the lower edge of the A bounding box divided by
  its size (A = the export's PRE foreground, voxel centres); ``log(|H| / |A|)``; ``log((|T| + 1) / (|H| + 1))``.
  H = ``scaffold.core_mask`` (PRE IDs 1, 3), T = PRE IDs 1, 2, 3. Refused when H is empty, leaves A, or touches the
  frame edge (core cut by the FOV); A touching the frame edge is recorded, not refused.
- ``standardise_keys``: mean and population sd over the eligible donors only; sd floor 1e-6; a dimension whose sd is
  at or below the floor is set to 0 for everyone (the literal reading of "áp dụng sàn như trên", C2.4).
- ``rank``: L2 distance, ties by ``sha256(salt|alias)`` with the salt kept in the private store.
- ``plan_query`` (C1.5, C2.6): ``NO_PRIOR_AVAILABLE`` below 6 eligible donors in the compatible group (k is never
  lowered; the fallback returns the base unchanged and is not a used prior); else the top 3 with stable
  ``softmax(-distance)`` weights (max weight and ``1 / sum(w^2)`` reported), the uniform control on the same three, and
  the wrong-donor control: the first three non-top-3 eligible donors in ``sha256(query|donor|2026)`` order with the
  same weight sequence. Excluded donors never come back through that permutation. ``MIN_DONORS`` = 6 and ``TOP_K``
  = 3 are locked by the card, not arguments; ``check_controls`` raises (a code error) before a plan whose controls
  break these rules is returned.
- ``aggregate`` (C2.4, C2.6): 4 slots x 24 = 96 numbers. ``"bank"`` standardises every active dimension by the mean
  and population sd of the query's eligible donors (floor 1e-6, non-varying dimension 0), inactive slots exactly 0,
  ``NO_SIGNAL`` before averaging when no active dimension varies (E0 exempt: always the zero vector). ``"l2"`` averages
  the raw vectors then divides each active slot by its L2 norm; ``global_mean_control`` is that over all eligible
  donors with uniform weights, computed before any bank normalisation.
- Cache keys: ``donor/features/<donor_input_hash>`` per donor; ``queries/<query_hash>/<eligible_set_hash>/<arm>``.

Pseudonymous aliases only; nothing here names a patient.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np

from .scaffold import core_mask

MIN_DONORS = 6
TOP_K = 3
SD_FLOOR = 1e-6
CONTROL_SEED = 2026
SLOTS, SLOT_DIM = 4, 24
PRIOR_DIM = SLOTS * SLOT_DIM
ARM_SLOTS = {"E0": (), "E1": (0,), "E2": (0, 1), "E3": (0, 1, 2), "E4": (0, 1, 2, 3)}
PRE_KEYS = ("pre_label", "pre_foreground", "frame_affine")
TUMOUR_IDS = (1, 2, 3)
DONOR_FIELDS = ("schema", "split_sha256", "policy_sha256", "qc_version", "transform_sha256", "encoder_sha256",
                "sequence_mode", "w_sha256", "id3_sha256", "support_sha256", "data_sha256", "params")
QUERY_FIELDS = ("schema", "split_sha256", "policy_sha256", "qc_version", "transform_sha256", "encoder_sha256",
                "sequence_mode", "pre_data_sha256", "params")


class Blocked(ValueError):
    """An unresolved duplicate or an identity conflict in the bank: the dependent branch is BLOCKED."""


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha256(value):
    """SHA-256 of canonical JSON (sorted keys, no NaN)."""
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _strings(values, name):
    values = frozenset(values)
    if not all(isinstance(v, str) and v for v in values):
        raise ValueError(f"{name} must hold nonempty strings")
    return values


@dataclass(frozen=True)
class Identity:
    """A patient group's identity: pseudonymous group key, aliases, hashed study UIDs and content fingerprints."""

    group: str
    aliases: frozenset = field(default_factory=frozenset)
    study_hashes: frozenset = field(default_factory=frozenset)
    content_hashes: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        if not isinstance(self.group, str) or not self.group:
            raise ValueError("group must be a nonempty string")
        for name in ("aliases", "study_hashes", "content_hashes"):
            object.__setattr__(self, name, _strings(getattr(self, name), name))


@dataclass(frozen=True)
class PreCase:
    """The query's PRE-only inputs on the export frame."""

    alias: str
    identity: Identity
    pre_label: np.ndarray
    pre_foreground: np.ndarray
    affine: np.ndarray

    @classmethod
    def from_export(cls, alias, identity, arrays):
        """Read ``PRE_KEYS`` from an export mapping by key; no other key is touched."""
        pre = {key: np.array(arrays[key], copy=True) for key in PRE_KEYS}
        return cls(alias, identity, pre["pre_label"], pre["pre_foreground"].astype(bool), pre["frame_affine"])


@dataclass(frozen=True)
class Donor:
    """One bank entry: identity, its own input hash (PRE and POST of the donor), raw retrieval key, group, QC
    (``pending`` until checked; only ``pass`` is eligible)."""

    alias: str
    identity: Identity
    input_hash: str
    key: tuple
    compatible: str
    qc: str = "pending"

    def __post_init__(self):
        key = tuple(float(v) for v in self.key)
        if len(key) != 5 or not all(np.isfinite(key)):
            raise ValueError(f"{self.alias}: the retrieval key must be 5 finite numbers")
        object.__setattr__(self, "key", key)
        if self.qc not in ("pass", "fail", "pending"):
            raise ValueError(f"{self.alias}: qc must be pass, fail or pending")


@dataclass(frozen=True)
class Query:
    """The query: alias, PRE-only identity and raw retrieval key (from ``retrieval_key`` on its PreCase)."""

    alias: str
    identity: Identity
    key: tuple

    @classmethod
    def from_pre(cls, case):
        key, _ = retrieval_key(case.pre_label, case.pre_foreground, case.affine)
        return cls(case.alias, case.identity, tuple(float(v) for v in key))


def _ras(points_zyx, affine):
    xyz = np.asarray(points_zyx, np.float64)[:, ::-1]
    affine = np.asarray(affine, np.float64)
    return xyz @ affine[:3, :3].T + affine[:3, 3]


def retrieval_key(pre_label, pre_foreground, affine):
    """``(key [5] float64, record)``, the PRE-only retrieval key of C2.5 (see the module docstring)."""
    label = np.asarray(pre_label)
    a = np.asarray(pre_foreground, bool)
    affine = np.asarray(affine, np.float64)
    if label.ndim != 3 or label.shape != a.shape:
        raise ValueError("pre_label and pre_foreground must share one [Z, Y, X] frame")
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or not np.allclose(affine[3], (0, 0, 0, 1)) \
            or abs(np.linalg.det(affine[:3, :3])) < 1e-9:
        raise ValueError("The frame affine must be finite and invertible")
    h = core_mask(label)
    t = np.isin(label, TUMOUR_IDS)
    if not h.any():
        raise ValueError("EMPTY_CORE")
    if (h & ~a).any():
        raise ValueError("CORE_OUTSIDE_FOREGROUND")
    edge = np.zeros(a.shape, bool)
    edge[[0, -1], :, :] = edge[:, [0, -1], :] = edge[:, :, [0, -1]] = True
    if (h & edge).any():
        raise ValueError("CORE_AT_FRAME_EDGE")
    ras_a = _ras(np.argwhere(a), affine)
    low, high = ras_a.min(axis=0), ras_a.max(axis=0)
    size = high - low
    if (size <= 0).any():
        raise ValueError("DEGENERATE_FOREGROUND_BOX")
    centroid = _ras(np.argwhere(h), affine).mean(axis=0)
    n_h, n_a, n_t = int(h.sum()), int(a.sum()), int(t.sum())
    key = np.array([*((centroid - low) / size), np.log(n_h / n_a), np.log((n_t + 1) / (n_h + 1))], np.float64)
    record = {"h_voxels": n_h, "a_voxels": n_a, "t_voxels": n_t, "a_touches_frame_edge": bool((a & edge).any()),
              "a_box_ras_mm": [low.tolist(), high.tolist()]}
    return key, record


def check_roster(roster):
    """Refuse duplicate aliases, a group with two entries, and identity fragments shared by two groups."""
    seen_alias, seen_group, owner = {}, {}, {}
    for donor in roster:
        if donor.alias in seen_alias:
            raise Blocked(f"duplicate roster alias {donor.alias}")
        seen_alias[donor.alias] = donor
        if donor.identity.group in seen_group:
            raise Blocked(f"group of {donor.alias} already holds {seen_group[donor.identity.group]}: one locked pair "
                          "per patient")
        seen_group[donor.identity.group] = donor.alias
        fragments = ([("alias", a) for a in donor.identity.aliases | {donor.alias}]
                     + [("study", s) for s in donor.identity.study_hashes]
                     + [("content", c) for c in donor.identity.content_hashes])
        for fragment in fragments:
            other = owner.setdefault(fragment, donor.identity.group)
            if other != donor.identity.group:
                raise Blocked(f"{fragment[0]} shared by two patient groups ({donor.alias})")


def eligible_donors(query, roster, *, compatible):
    """``(eligible donors sorted by alias, audit record)``: the query's whole group out first, then the compatible
    group and passed QC. ``query`` is a ``Query`` or an ``Identity``-carrying object with ``alias``."""
    roster = list(roster)
    check_roster(roster)
    identity = query.identity
    q_aliases = identity.aliases | {query.alias}
    kept, audit = [], []
    for donor in roster:
        d = donor.identity
        same_group = d.group == identity.group
        touches = bool((d.aliases | {donor.alias}) & q_aliases or d.study_hashes & identity.study_hashes
                       or d.content_hashes & identity.content_hashes)
        if touches and not same_group:
            raise Blocked(f"{donor.alias} shares an identity fragment with the query but not its group")
        if same_group or touches:
            audit.append({"donor": donor.alias, "reason": "QUERY_GROUP"})
        elif donor.compatible != compatible:
            audit.append({"donor": donor.alias, "reason": "INCOMPATIBLE_GROUP"})
        elif donor.qc != "pass":
            audit.append({"donor": donor.alias, "reason": f"QC_{donor.qc.upper()}"})
        else:
            kept.append(donor)
    kept.sort(key=lambda d: d.alias)
    return kept, {"roster": len(roster), "eligible": len(kept), "excluded": audit, "compatible": compatible}


def standardise_keys(query_key, donor_keys, *, floor=SD_FLOOR):
    """``(query standardised, donors standardised, statistics)`` from the eligible donors' keys only."""
    donors = np.asarray(donor_keys, np.float64)
    q = np.asarray(query_key, np.float64)
    if donors.ndim != 2 or donors.shape[1] != q.shape[0] or not len(donors):
        raise ValueError("Need at least one donor key of the query's length")
    mean, sd = donors.mean(axis=0), donors.std(axis=0)
    varying = sd > floor
    scale = np.maximum(sd, floor)
    q_std = np.where(varying, (q - mean) / scale, 0.0)
    d_std = np.where(varying, (donors - mean) / scale, 0.0)
    return q_std, d_std, {"mean": mean.tolist(), "sd": sd.tolist(), "zeroed_dimensions": np.flatnonzero(~varying).tolist()}


def tie_hash(salt, alias):
    """The salted alias hash that breaks equal distances."""
    if not isinstance(salt, str) or not salt:
        raise ValueError("A nonempty private salt is required")
    return _sha(f"{salt}|{alias}")


def rank(query_key, donors, *, salt):
    """``[(donor, distance)]`` by L2 distance on keys standardised over ``donors``, ties by ``tie_hash``."""
    donors = list(donors)
    q_std, d_std, _ = standardise_keys(query_key, [d.key for d in donors])
    distance = np.sqrt(((d_std - q_std) ** 2).sum(axis=1))
    order = sorted(range(len(donors)), key=lambda i: (float(distance[i]), tie_hash(salt, donors[i].alias)))
    return [(donors[i], float(distance[i])) for i in order]


def softmax_weights(distances):
    """Stable ``softmax(-distance)``; sums to 1."""
    d = np.asarray(distances, np.float64)
    e = np.exp(-(d - d.min()))
    w = e / e.sum()
    return w


def control_order(query_alias, donors, *, seed=CONTROL_SEED):
    """Donors in ``sha256(query|donor|seed)`` order (the wrong-donor control's order)."""
    return sorted(donors, key=lambda d: _sha(f"{query_alias}|{d.alias}|{seed}"))


def fallback(base):
    """NO_PRIOR_AVAILABLE: the base output itself, unchanged; never counted as a used prior."""
    return base


def check_controls(plan):
    """Raise ``AssertionError`` (a code error, never a data outcome) unless a ``PRIOR_AVAILABLE`` plan keeps the card's
    controls (C2.6): ``TOP_K`` distinct top donors with ``TOP_K`` weights; the uniform control on the same donors with
    ``TOP_K`` weights of 1 / ``TOP_K``; the wrong-donor control on ``TOP_K`` distinct donors, none in the top set, with
    the top's weight sequence (one weight per donor); every control donor in the eligible set."""
    top, weights = list(plan["top"]), list(plan["weights"])
    uniform, wrong = plan["uniform_control"], plan["wrong_donor_control"]
    donors = list(wrong["donors"])
    broken = []
    if len(top) != TOP_K or len(set(top)) != TOP_K or len(weights) != TOP_K:
        broken.append(f"top: {len(set(top))} distinct donors and {len(weights)} weights, not {TOP_K}")
    if list(uniform["donors"]) != top or list(uniform["weights"]) != [1.0 / TOP_K] * TOP_K:
        broken.append(f"uniform control: not the top donors with {TOP_K} weights of 1/{TOP_K}")
    if len(donors) != TOP_K or len(set(donors)) != TOP_K:
        broken.append(f"wrong-donor control: {len(set(donors))} distinct donors, not {TOP_K}")
    if set(donors) & set(top):
        broken.append("wrong-donor control overlaps the top set")
    if len(wrong["weights"]) != len(donors) or list(wrong["weights"]) != weights:
        broken.append(f"wrong-donor control: {len(wrong['weights'])} weights for {len(donors)} donors, or not the "
                      "top's weight sequence")
    if not (set(top) | set(donors)) <= set(plan["eligible"]):
        broken.append("a control donor outside the eligible set")
    if broken:
        raise AssertionError(f"{plan['query']}: the plan breaks the card's controls ({'; '.join(broken)}): a code error")


def plan_query(query, roster, *, compatible, salt, control_seed=CONTROL_SEED):
    """The query's donors, weights and controls; see the module docstring. ``query`` is a ``Query``. ``MIN_DONORS``
    and ``TOP_K`` are the card's values, not arguments; ``check_controls`` runs before a plan is returned."""
    eligible, audit = eligible_donors(query, roster, compatible=compatible)
    out = {"query": query.alias, "compatible": compatible, "audit": audit, "eligible": [d.alias for d in eligible]}
    if len(eligible) < MIN_DONORS:
        return {**out, "status": "NO_PRIOR_AVAILABLE", "prior_used": False,
                "reason": f"{len(eligible)} eligible donors < {MIN_DONORS}"}
    ranked = rank(query.key, eligible, salt=salt)
    top = ranked[:TOP_K]
    weights = softmax_weights([d for _, d in top])
    top_aliases = {d.alias for d, _ in top}
    wrong = control_order(query.alias, [d for d in eligible if d.alias not in top_aliases], seed=control_seed)[:TOP_K]
    plan = {**out, "status": "PRIOR_AVAILABLE", "prior_used": True,
            "ranking": [{"donor": d.alias, "distance": dist} for d, dist in ranked],
            "top": [d.alias for d, _ in top], "weights": weights.tolist(),
            "max_weight": float(weights.max()), "effective_donors": float(1.0 / np.sum(weights ** 2)),
            "uniform_control": {"donors": [d.alias for d, _ in top], "weights": [1.0 / TOP_K] * TOP_K},
            "wrong_donor_control": {"donors": [d.alias for d in wrong], "weights": weights.tolist(),
                                    "seed": control_seed}}
    check_controls(plan)
    return plan


def _active_dims(arm):
    if arm not in ARM_SLOTS:
        raise ValueError(f"Unknown arm {arm!r}")
    return np.concatenate([np.arange(s * SLOT_DIM, (s + 1) * SLOT_DIM) for s in ARM_SLOTS[arm]]).astype(int) \
        if ARM_SLOTS[arm] else np.zeros(0, int)


def _stats_checksum(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(np.asarray(array, np.float64))
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def aggregate(vectors, weights, arm, *, candidates=None, normalisation="bank", floor=SD_FLOOR):
    """``(prior [96] or None, record)`` from the selected donors' raw vectors and weights; see the module doc.

    ``candidates`` (the query's eligible donors' raw vectors) give the ``"bank"`` statistics. ``record["status"]``
    is ``OK``, ``ZERO_E0`` or ``NO_SIGNAL`` (no prior is formed)."""
    vectors = np.asarray(vectors, np.float64)
    weights = np.asarray(weights, np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != PRIOR_DIM or weights.shape != (len(vectors),):
        raise ValueError("vectors must be [k, 96] with one weight per row")
    if not np.isfinite(vectors).all() or not np.isfinite(weights).all() or abs(weights.sum() - 1.0) > 1e-9 \
            or (weights < 0).any():
        raise ValueError("vectors and weights must be finite; weights nonnegative and summing to 1")
    dims = _active_dims(arm)
    if not len(dims):
        return np.zeros(PRIOR_DIM, np.float64), {"status": "ZERO_E0", "arm": arm}
    if normalisation == "bank":
        pool = np.asarray(candidates, np.float64)
        if pool.ndim != 2 or pool.shape[1] != PRIOR_DIM or not len(pool) or not np.isfinite(pool).all():
            raise ValueError("bank normalisation needs the eligible donors' finite [m, 96] vectors")
        mean, sd = pool.mean(axis=0), pool.std(axis=0)
        varying = np.zeros(PRIOR_DIM, bool)
        varying[dims] = sd[dims] > floor
        record = {"arm": arm, "normalisation": "bank", "candidates": len(pool),
                  "stats_sha256": _stats_checksum(mean, sd), "varying_active_dims": int(varying.sum())}
        if not varying.any():
            return None, {**record, "status": "NO_SIGNAL"}
        z = np.where(varying, (vectors - mean) / np.maximum(sd, floor), 0.0)
        return weights @ z, {**record, "status": "OK"}
    if normalisation == "l2":
        raw = weights @ vectors
        prior = np.zeros(PRIOR_DIM, np.float64)
        norms = {}
        for slot in ARM_SLOTS[arm]:
            block = raw[slot * SLOT_DIM:(slot + 1) * SLOT_DIM]
            norm = float(np.linalg.norm(block))
            norms[slot] = norm
            if norm > floor:
                prior[slot * SLOT_DIM:(slot + 1) * SLOT_DIM] = block / norm
        record = {"arm": arm, "normalisation": "l2", "slot_norms": norms}
        if not any(n > floor for n in norms.values()):
            return None, {**record, "status": "NO_SIGNAL"}
        return prior, {**record, "status": "OK"}
    raise ValueError(f"Unknown normalisation {normalisation!r}")


def global_mean_control(candidates, arm):
    """The bank-mean control: the eligible donors' raw vectors averaged before bank normalisation, per-slot L2."""
    pool = np.asarray(candidates, np.float64)
    if pool.ndim != 2 or not len(pool):
        raise ValueError("The global mean needs the eligible donors' vectors")
    return aggregate(pool, np.full(len(pool), 1.0 / len(pool)), arm, normalisation="l2")


def _exact_fields(fields, allowed, name):
    if not isinstance(fields, dict) or set(fields) != set(allowed):
        raise ValueError(f"{name} needs exactly the fields {allowed}")


def donor_input_hash(fields):
    """The donor's own input hash over ``DONOR_FIELDS`` (its PRE and POST data may enter here)."""
    _exact_fields(fields, DONOR_FIELDS, "donor_input_hash")
    return canonical_sha256(fields)


def donor_cache_key(fields):
    return f"donor/features/{donor_input_hash(fields)}"


POST_NAME = re.compile(r"(^|[_\W])post(?!erior)")
ARM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _has_post(value):
    """True when a key anywhere inside names a POST field (``post``, ``post_t1ce``, ``query_post``; not
    ``posterior``)."""
    if isinstance(value, dict):
        return any(POST_NAME.search(str(k).lower()) or _has_post(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_has_post(v) for v in value)
    return False


def query_hash(fields):
    """The query's hash over ``QUERY_FIELDS``; refuses any POST field anywhere inside."""
    _exact_fields(fields, QUERY_FIELDS, "query_hash")
    if _has_post(fields):
        raise ValueError("A query hash may not carry POST fields")
    pre = fields["pre_data_sha256"]
    if not isinstance(pre, dict) or not pre or not all(str(k).startswith("pre_") for k in pre):
        raise ValueError("pre_data_sha256 must map pre_* names to hashes")
    return canonical_sha256(fields)


def eligible_set_hash(eligible, *, compatible):
    """Hash of the eligible set: sorted donor input hashes and the compatible group (the query is never in it)."""
    return canonical_sha256({"compatible": compatible, "donors": sorted(d.input_hash for d in eligible)})


def query_cache_key(query_fields, eligible, arm, *, compatible):
    if not isinstance(arm, str) or not ARM_NAME.fullmatch(arm):
        raise ValueError(f"Invalid arm name {arm!r}")
    return f"queries/{query_hash(query_fields)}/{eligible_set_hash(eligible, compatible=compatible)}/{arm}"
