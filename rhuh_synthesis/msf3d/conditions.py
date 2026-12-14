"""EXP-2026-029 conditions (card §2.1, §3.2): the clean condition C on the latent grid, the prompts and their token
lock, the prompt dropout draw, and the two input paths.

C = [zPRE (4), mPRE1, mPRE2, mPRE3, K, F, alpha] -> [10, d, h, w]. The six maps are 8 x 8 x 8 means aligned to the MODEL
grid (``pool8``; the model shape is a multiple of 64, the latent factor is 8): the fraction of PRE ID1 / ID2 / ID3, the
fraction of K, the fraction of F and the mean of alpha, never rounded. K at 1 mm stays binary and is hashed separately.
zPRE = s * mean(E(PRE)) comes from the caller (``pre_image`` is returned on the model grid for that). Geometric
padding is the background value (image 0, label 0, K/F/alpha 0) and is flagged by ``inside_source``.

Paths (card §2.1):
- ``pre_scenario_inputs(pre_case, pre_geometry, frame, scenario)``: a ``PreCase``, its locked ``PreGeometry3D``, the
  same ``ModelFrame`` and a ``Scenario`` (K0 or K1s, h 0/1) only. Nothing else is accepted (exact types), the lock is
  recomputed, the frame must be the locked one. No POST array, path, support, coordinate, K_obs or h_obs can reach it.
  Changing the scenario changes K, U, the K map, h, the prompts and the cache key; never the frame, F, alpha, the PRE
  arrays, the latent shape or the noise key (the noise streams are named from the case only).
- ``observed_inputs(case_refs)`` (``training_pair`` / ``oracle_capacity``): the same PRE part plus the TRAIN targets
  opened after the lock, with K_obs = ANY8(W) ∩ A (cells from source index 0, EXP022) and h_obs = ID3 present anywhere
  in the POST label. Marked ``oracle``. A BLOCKED pair is refused, never substituted.

Prompts (card §3.2) are exact strings; ``check_tokens(tokenizer)`` takes the tokenizer as an argument (the pinned SD1.5
snapshot's tokenizer is not cached on the design laptop) and locks the 77-token IDs. Dropout (one draw per pair):
image only 0.05, label only 0.05, both 0.05, neither 0.85, exclusive, on u in [0, 1) in that order; a dropped prompt
becomes "" (the empty string's CLIP embedding); the PRE channels are never dropped.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .. import k1_joint_refine_geometry as KG
from ..k1_pre_scenario import LockError, PreCase, Scenario, u_of
from . import rng
from .geometry import LOCKED_ARRAYS, ModelFrame, PreGeometry3D, verify_lock

CHANNELS = ("zPRE0", "zPRE1", "zPRE2", "zPRE3", "mPRE1", "mPRE2", "mPRE3", "K", "F", "alpha")
MAP_CHANNELS = CHANNELS[4:]
PATHS = ("training_pair", "oracle_capacity", "pre_scenario", "text_reference")
CELL = 8
TOKENS = 77
PROMPT_STEM = "a postoperative brain T1 contrast MRI {kind}"
PROMPT_TAIL = {1: " with a resection cavity and a residual enhancing tumor",
               0: " with a resection cavity and no residual enhancing tumor"}
DROPOUT = (("image_only", 0.05), ("label_only", 0.10), ("both", 0.15), ("neither", 1.0))  # upper bounds on u
DROPOUT_P = {"image_only": 0.05, "label_only": 0.05, "both": 0.05, "neither": 0.85}
NOISE_VERSION = "msf3d-029-noise-key-v1"


class PostAccessError(RuntimeError):
    """Raised by ``PostSentinel`` on any POST access from the PRE-only path."""


class BlockedPairError(ValueError):
    """A TRAIN pair that is BLOCKED (missing POST support in A, W not available, ...)."""


class PostSentinel:
    """Stands where a POST array would be; any use raises ``PostAccessError`` (tests and guards)."""

    def __init__(self, name="POST"):
        object.__setattr__(self, "_name", name)

    def _refuse(self, *args, **kwargs):
        raise PostAccessError(f"POST access ({object.__getattribute__(self, '_name')}) on the PRE-only path")

    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        self._refuse()

    __getitem__ = __array__ = __iter__ = __len__ = __bool__ = __float__ = __int__ = _refuse


def _sha(value):
    return rng.array_sha256(np.asarray(value))


def _json_sha256(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------------------------------- maps ----

def pool8(x):
    """Mean over 8 x 8 x 8 cells aligned to index 0 of the model grid: [..., Z, Y, X] -> [..., Z/8, Y/8, X/8]
    float32 (accumulated in float64). Refuses shapes that are not multiples of 8."""
    x = np.asarray(x)
    if x.ndim < 3 or any(n % CELL for n in x.shape[-3:]):
        raise ValueError(f"pool8 needs [..., Z, Y, X] with multiples of {CELL}, got {tuple(x.shape)}")
    z, y, w = x.shape[-3:]
    lead = x.shape[:-3]
    cells = np.asarray(x, np.float64).reshape(*lead, z // CELL, CELL, y // CELL, CELL, w // CELL, CELL)
    return cells.mean(axis=(-5, -3, -1)).astype(np.float32)


def condition_maps(pre_label, k, f, alpha):
    """``(maps [6, d, h, w] float32, record)`` on the model grid: PRE ID1/ID2/ID3 fractions, K fraction, F fraction,
    alpha mean (card §3.2). ``record`` holds the hashes of K at 1 mm (binary) and of each pooled map."""
    pre_label = np.asarray(pre_label)
    k, f = np.asarray(k), np.asarray(f)
    alpha = np.asarray(alpha, np.float32)
    shape = pre_label.shape
    if pre_label.ndim != 3 or any(v.shape != shape for v in (k, f, alpha)):
        raise ValueError("pre_label, K, F and alpha must share one model-grid [Z, Y, X]")
    if pre_label.dtype.kind not in "iu" or not np.isin(pre_label, (0, 1, 2, 3)).all():
        raise ValueError("The PRE label must hold integer IDs 0..3")
    if k.dtype != bool or f.dtype != bool:
        raise ValueError("K and F must be boolean masks")
    if not np.isfinite(alpha).all() or float(alpha.min(initial=0)) < 0 or float(alpha.max(initial=0)) > 1:
        raise ValueError("alpha must be finite in [0, 1]")
    stack = np.stack([pool8(pre_label == 1), pool8(pre_label == 2), pool8(pre_label == 3), pool8(k), pool8(f),
                      pool8(alpha)])
    record = {"channels": list(MAP_CHANNELS), "cell": CELL, "cell_origin": "model grid index 0",
              "K_1mm_sha256": _sha(k), "K_1mm_voxels": int(k.sum()),
              "maps_sha256": {name: _sha(stack[i]) for i, name in enumerate(MAP_CHANNELS)},
              "latent_shape_zyx": list(stack.shape[1:])}
    return stack, record


def condition_stack(z_pre, maps):
    """C = cat(zPRE [4, d, h, w], maps [6, d, h, w]) -> [10, d, h, w] (numpy or torch, in the order ``CHANNELS``)."""
    if hasattr(z_pre, "detach"):
        import torch

        maps_t = torch.as_tensor(maps, dtype=z_pre.dtype, device=z_pre.device)
        if z_pre.ndim != 4 or z_pre.shape[0] != 4 or maps_t.shape != (6, *z_pre.shape[1:]):
            raise ValueError("zPRE must be [4, d, h, w] and the maps [6, d, h, w] on the same grid")
        return torch.cat([z_pre, maps_t], dim=0)
    z_pre, maps = np.asarray(z_pre, np.float32), np.asarray(maps, np.float32)
    if z_pre.ndim != 4 or z_pre.shape[0] != 4 or maps.shape != (6, *z_pre.shape[1:]):
        raise ValueError("zPRE must be [4, d, h, w] and the maps [6, d, h, w] on the same grid")
    return np.concatenate([z_pre, maps], axis=0)


# ---------------------------------------------------------------------------------------- prompts ----

def _presence(h):
    if isinstance(h, bool) or h not in (0, 1):
        raise ValueError("h is the integer 0 or 1")
    return int(h)


def prompts(h):
    """``(image_text, label_text)``: the card §3.2 pair for rET presence h."""
    h = _presence(h)
    return (PROMPT_STEM.format(kind="image") + PROMPT_TAIL[h], PROMPT_STEM.format(kind="label") + PROMPT_TAIL[h])


def _ids(tokenizer, text, **kwargs):
    out = tokenizer(text, **kwargs)
    ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out.input_ids
    return [int(v) for v in ids]


def check_tokens(tokenizer, *, expected_sha256=None, name=None):
    """Lock the 77-token IDs of the four prompts and of "" with ``tokenizer`` (an SD1.5 ``CLIPTokenizer`` at run time).

    Checks: no prompt is truncated (its untruncated length <= 77), the h = 0 / h = 1 prompts differ inside the 77
    tokens for both streams, image and label differ, and ``expected_sha256`` (a pinned lock) matches when given."""
    texts = {"image_h1": prompts(1)[0], "label_h1": prompts(1)[1], "image_h0": prompts(0)[0],
             "label_h0": prompts(0)[1], "empty": ""}
    ids, lengths = {}, {}
    for key, text in texts.items():
        lengths[key] = len(_ids(tokenizer, text, truncation=False))
        ids[key] = _ids(tokenizer, text, padding="max_length", max_length=TOKENS, truncation=True)
        if len(ids[key]) != TOKENS:
            raise ValueError(f"{key}: the tokenizer did not return {TOKENS} IDs")
    problems = [f"{key} is truncated ({n} > {TOKENS} tokens)" for key, n in lengths.items() if n > TOKENS]
    differs = {}
    for stream in ("image", "label"):
        diff = [i for i, (a, b) in enumerate(zip(ids[f"{stream}_h0"], ids[f"{stream}_h1"])) if a != b]
        differs[stream] = diff
        if not diff:
            problems.append(f"the {stream} prompts for h = 0 and h = 1 have the same {TOKENS} token IDs")
    if ids["image_h1"] == ids["label_h1"] or ids["image_h0"] == ids["label_h0"]:
        problems.append("the image and label prompts have the same token IDs")
    lock = _json_sha256({"texts": texts, "ids": ids})
    if expected_sha256 is not None and lock != expected_sha256:
        problems.append("the token IDs differ from the pinned lock")
    if problems:
        raise ValueError("Token check failed: " + "; ".join(problems))
    return {"tokenizer": name or getattr(tokenizer, "name_or_path", type(tokenizer).__name__), "texts": texts,
            "ids": ids, "untruncated_lengths": lengths, "h_difference_positions": differs, "sha256": lock}


def dropout_draw(u):
    """Which prompts become "" for one training pair, from u in [0, 1): image_only [0, .05), label_only [.05, .10),
    both [.10, .15), neither [.15, 1). Returns ``{case, drop_image, drop_label, u}``."""
    u = float(u)
    if not np.isfinite(u) or u < 0.0 or u >= 1.0:
        raise ValueError("u must lie in [0, 1)")
    case = next(name for name, upper in DROPOUT if u < upper)
    return {"case": case, "drop_image": case in ("image_only", "both"), "drop_label": case in ("label_only", "both"),
            "u": u}


def dropped_prompts(h, draw):
    """The (image_text, label_text) pair after a ``dropout_draw``: "" for a dropped stream."""
    image_text, label_text = prompts(h)
    return ("" if draw["drop_image"] else image_text, "" if draw["drop_label"] else label_text)


# ------------------------------------------------------------------------------------------ paths ----

@dataclass(frozen=True)
class TrainTargets:
    """The TRAIN POST targets of one case on its source frame, opened after the PRE lock verified (``cohort``).

    ``target_ids`` = POST IDs 0/2/3 plus ID1 = W only where the POST label is 0 and the voxel is valid; ``valid`` =
    A ∩ POST support (unknown is never negative: metrics use ``valid``). ``k_obs`` = ANY8(W) ∩ A; ``h_obs`` = ID3
    anywhere in the POST label. ``status`` READY or BLOCKED (``reasons``)."""

    alias: str
    lock_sha256: str
    status: str
    reasons: tuple
    post_label: np.ndarray = field(repr=False)
    target_ids: np.ndarray = field(repr=False)
    post_image: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    w: np.ndarray = field(repr=False)
    k_obs: np.ndarray = field(repr=False)
    h_obs: int = 0
    record: dict = field(repr=False, default_factory=dict)


@dataclass(frozen=True)
class CaseRefs:
    """What ``observed_inputs`` takes: the PreCase, its locked geometry and the TRAIN targets opened under that lock."""

    pre_case: PreCase
    geometry: PreGeometry3D
    targets: TrainTargets


def noise_key(pre_case, frame):
    """The case-level key the sampling noise streams are named from: case hash and latent shape, never the scenario."""
    return {"version": NOISE_VERSION, "alias": pre_case.alias, "case_sha256": pre_case.sha256,
            "latent_shape": [4, *frame.latent_shape_zyx]}


def noise_streams(key, seed_image, seed_label):
    """The named rng streams of the two initial sampling volumes (independent by name even for equal seeds)."""
    for seed in (seed_image, seed_label):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("Seeds are integers")
    digest = _json_sha256(key)
    return {"image": ("sample_init", "image", digest, int(seed_image)),
            "label": ("sample_init", "label", digest, int(seed_label))}


def _check_geometry(pre_case, pre_geometry, frame):
    if type(pre_case) is not PreCase or type(pre_geometry) is not PreGeometry3D or type(frame) is not ModelFrame:
        raise TypeError("The PRE path takes a PreCase, its PreGeometry3D and its ModelFrame only")
    if pre_geometry.case_sha256 != pre_case.sha256 or pre_geometry.alias != pre_case.alias:
        raise LockError("The geometry belongs to another PreCase")
    if set(pre_geometry.arrays) - set(LOCKED_ARRAYS):
        raise LockError("The geometry carries arrays outside the PRE allowlist")
    lock = verify_lock(pre_geometry)
    if frame != pre_geometry.frame or frame.record() != pre_geometry.frame.record():
        raise LockError("The frame is not the locked model frame of this case")
    return lock


def _pre_part(pre_case, geometry, frame, k, h):
    pre_label = frame.to_model(np.asarray(pre_case.pre_label, np.uint8), 0)
    f = frame.to_model(geometry.arrays["F"], False)
    alpha = frame.to_model(geometry.arrays["alpha"], np.float32(0))
    k_model = frame.to_model(np.asarray(k, bool), False)
    maps, record = condition_maps(pre_label, k_model, f, alpha)
    image_text, label_text = prompts(h)
    pre_image = frame.to_model(np.asarray(pre_case.pre_image, np.float32), np.float32(0))
    key = noise_key(pre_case, frame)
    return {"alias": pre_case.alias, "lock": geometry.lock_sha256, "frame": frame.record(), "pre_image": pre_image,
            "pre_label": pre_label, "K": k_model, "F": f, "alpha": alpha, "inside_source": frame.inside_source(),
            "maps": maps, "maps_record": record, "channels": list(CHANNELS), "h": int(h),
            "prompts": {"image": image_text, "label": label_text},
            "latent_shape": [4, *frame.latent_shape_zyx], "noise_key": key,
            "hashes": {"pre_image": _sha(pre_image), "pre_label": _sha(pre_label), "F": _sha(f), "alpha": _sha(alpha),
                       "K_1mm": record["K_1mm_sha256"], "K_pooled": record["maps_sha256"]["K"],
                       "maps": _sha(maps), "noise_key": _json_sha256(key)}}


def pre_scenario_inputs(pre_case, pre_geometry, frame, scenario):
    """The PRE-only inputs of one scenario on the model grid (module docstring)."""
    lock = _check_geometry(pre_case, pre_geometry, frame)
    if type(scenario) is not Scenario:
        raise TypeError("The scenario must be a k1_pre_scenario.Scenario (K0 or K1s, presence 0 or 1)")
    if f"U_{scenario.frame}" not in pre_geometry.arrays:
        raise ValueError(f"{scenario.frame} is NA for this case ({pre_geometry.record['K']['pair_na']})")
    out = _pre_part(pre_case, pre_geometry, frame, pre_geometry.arrays[scenario.frame], scenario.presence)
    out["U"] = frame.to_model(pre_geometry.arrays[f"U_{scenario.frame}"], False)
    out["hashes"]["U"] = _sha(out["U"])
    out.update(path="pre_scenario", oracle=False, scenario={"frame": scenario.frame, "presence": scenario.presence},
               cache_key=_json_sha256({"lock": lock, "frame": scenario.frame, "presence": scenario.presence,
                                       "path": "pre_scenario"}))
    return out


def observed_inputs(case_refs):
    """The observed TRAIN inputs (``training_pair`` / ``oracle_capacity``): K_obs, h_obs and the targets on the model
    grid (target image and IDs padded with background 0; ``valid`` padded False; ``domain`` 0 = geometric padding,
    1 = inside the source but outside A, 2 = valid (A ∩ POST support), 3 = A without POST support)."""
    if type(case_refs) is not CaseRefs:
        raise TypeError("observed_inputs takes a CaseRefs")
    pre_case, geometry, targets = case_refs.pre_case, case_refs.geometry, case_refs.targets
    frame = geometry.frame
    lock = _check_geometry(pre_case, geometry, frame)
    if type(targets) is not TrainTargets or targets.alias != pre_case.alias or targets.lock_sha256 != lock:
        raise LockError("The targets were not opened under this case's lock")
    if targets.status != "READY":
        raise BlockedPairError(f"{targets.alias}: BLOCKED ({', '.join(targets.reasons)}); never substituted")
    a = np.asarray(pre_case.pre_foreground, bool)
    k_obs = np.asarray(targets.k_obs, bool)
    expected = KG.cell_any(np.asarray(targets.w, bool), CELL)[1] & a
    if not np.array_equal(k_obs, expected):
        raise LockError("K_obs is not ANY8(W) ∩ A")
    h_obs = int((np.asarray(targets.post_label) == 3).any())
    if h_obs != targets.h_obs:
        raise LockError("h_obs is not the presence of ID3 in the POST label")
    out = _pre_part(pre_case, geometry, frame, k_obs, h_obs)
    out["U"] = frame.to_model(u_of(k_obs, a), False)
    valid = np.asarray(targets.valid, bool)
    domain = np.where(valid, 2, np.where(a, 3, 1)).astype(np.uint8)
    out.update(path="observed_train", oracle=True, scenario={"frame": "K_obs", "presence": h_obs},
               target_image=frame.to_model(np.asarray(targets.post_image, np.float32), np.float32(0)),
               target_ids=frame.to_model(np.asarray(targets.target_ids, np.uint8), 0),
               valid=frame.to_model(valid, False), domain=frame.to_model(domain, 0),
               cache_key=_json_sha256({"lock": lock, "frame": "K_obs", "presence": h_obs, "path": "observed_train",
                                       "K_obs": _sha(k_obs)}))
    out["hashes"].update(U=_sha(out["U"]), target_image=_sha(out["target_image"]), target_ids=_sha(out["target_ids"]),
                         valid=_sha(out["valid"]))
    return out


__all__ = [
    "CHANNELS",
    "DROPOUT_P",
    "PATHS",
    "BlockedPairError",
    "CaseRefs",
    "PostAccessError",
    "PostSentinel",
    "TrainTargets",
    "check_tokens",
    "condition_maps",
    "condition_stack",
    "dropout_draw",
    "dropped_prompts",
    "noise_key",
    "noise_streams",
    "observed_inputs",
    "pool8",
    "pre_scenario_inputs",
    "prompts",
]
