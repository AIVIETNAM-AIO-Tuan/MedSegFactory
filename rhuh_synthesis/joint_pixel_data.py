"""Accepted-TRAIN-only, native-grid data for EXP-2026-018's two-patch pilot.

Selection is explicitly target-informed TRAIN capacity sampling. Candidate crops
come only from the PRE core bounding-box centre and a fixed offset grid. No VAE,
resampling, weak cavity teacher, observed POST condition, or test export is used.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

SPLIT_SHA256_LF = "5c54b1714e36ed23fe3d3e3a410d2fd8f1fa547961f124df52bf106d822ff55b"
POLICY_SHA256 = "bbcbf543f0938758e99a7fac95bf9c5710de7acca0622a47ab418207f7b8d301"
KEYS = ("pre_image", "post_image", "pre_label", "label", "pre_foreground", "post_foreground",
        "post_support", "frame_affine")
CONNECTIVITY = np.ones((3, 3, 3), bool)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _roster(root, expected_split, expected_policy):
    split_path = root / "split/split.json"
    policy_path = root / "registration_policy/acceptance_policy_v1.json"
    split_lf = hashlib.sha256(split_path.read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()
    if split_lf != expected_split or _sha(policy_path) != expected_policy:
        raise ValueError("Authoritative split/policy checksum mismatch")
    split, policy = _read(split_path), _read(policy_path)
    if policy.get("status") != "FROZEN":
        raise ValueError("Acceptance policy is not frozen")
    roles = {k: set(split["roles"][k]["patients"]) for k in ("train", "val", "test")}
    if any(roles[a] & roles[b] for a, b in itertools.combinations(roles, 2)):
        raise ValueError("Frozen patient roles overlap")
    members = sorted(roles["train"] - set(policy["excluded_training"]))
    if len(members) < 2:
        raise ValueError("Fewer than two accepted TRAIN members")
    return members, {"split_sha256_lf": split_lf, "policy_sha256": _sha(policy_path)}


def _arrays(root, member, split_hash):
    # Validate membership in _roster before calling. Never follow arbitrary paths
    # found in manifests/sidecars, nor open exports from val or test directories.
    if Path(member).name != member or member in (".", ".."):
        raise ValueError("Invalid TRAIN member name")
    folder = root / "export_v1/train"
    source, side = folder / (member + ".npz"), folder / (member + ".json")
    meta = _read(side)
    digest = _sha(source)
    if (meta.get("role") != "train" or meta.get("patient") != member
            or meta.get("split_sha256") != split_hash or meta.get("npz_sha256") != digest):
        raise ValueError("TRAIN export identity/hash mismatch")
    with np.load(source, allow_pickle=False) as archive:
        if not set(KEYS).issubset(archive.files):
            raise ValueError("Required TRAIN array keys missing")
        a = {k: np.array(archive[k], copy=True) for k in KEYS}
    shape = a["pre_label"].shape
    if len(shape) != 3 or any(x < 1 for x in shape) or any(a[k].shape != shape for k in KEYS[:-1]):
        raise ValueError("TRAIN arrays must share one nonempty [Z,Y,X] frame")
    affine = a["frame_affine"]
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], (0, 0, 0, 1))
            or not np.allclose(affine[:3, :3].T @ affine[:3, :3], np.eye(3), atol=1e-6)):
        raise ValueError("Expected finite orthogonal 1 mm frame affine")
    if not np.allclose(np.asarray(meta["frame"]["affine_ras"]), affine, atol=1e-6):
        raise ValueError("Sidecar and array affine disagree")
    if tuple(meta["frame"]["shape_xyz"]) != shape[::-1]:
        raise ValueError("Sidecar frame shape disagrees")
    for k in ("pre_image", "post_image"):
        if not np.isfinite(a[k]).all() or a[k].min() < 0 or a[k].max() > 1:
            raise ValueError("TRAIN intensities must be finite in [0,1]")
    for k in ("pre_label", "label"):
        if a[k].dtype.kind not in "iu" or not np.isin(a[k], (0, 1, 2, 3)).all():
            raise ValueError("TRAIN labels must be integer IDs 0..3")
    if (a["label"] == 1).any():
        raise ValueError("Official POST export must not silently introduce a cavity ID1")
    for k in ("pre_foreground", "post_foreground", "post_support"):
        if not np.isin(a[k], (0, 1)).all():
            raise ValueError("TRAIN validity masks must be binary")
        a[k] = a[k].astype(bool)
    if _sha(source) != digest:
        raise ValueError("TRAIN source changed during read")
    return a, {"source": str(source.resolve()), "source_sha256": digest,
               "sidecar_sha256": _sha(side), "member": member}


def _components(label):
    cc, n = ndimage.label(label == 3, structure=CONNECTIVITY)
    rows = []
    for component in range(1, n + 1):
        pts = np.argwhere(cc == component)
        lo, hi = pts.min(0), pts.max(0) + 1
        rows.append({"index": component, "lo": lo, "hi": hi, "voxels": len(pts),
                     "small": bool(np.all((hi - lo)[1:] < 3))})
    return cc, rows


def _candidates(pre_label, patch_shape):
    core = np.isin(pre_label, (1, 3))
    pts = np.argwhere(core)
    if not pts.size or np.any(np.asarray(pre_label.shape) < patch_shape):
        return [], core
    centre = np.rint((pts.min(0) + pts.max(0)) / 2).astype(int)
    starts = set()
    for offset in itertools.product((-16, -8, 0, 8, 16), (-16, 0, 16), (-16, 0, 16)):
        start = np.clip(centre + offset - patch_shape // 2, 0, np.asarray(pre_label.shape) - patch_shape)
        starts.add(tuple(int(x) for x in start))
    starts = sorted(starts, key=lambda s: (int(np.square(np.asarray(s) + patch_shape // 2 - centre).sum()), s))
    return starts, core


def _slice(start, shape):
    return tuple(slice(int(s), int(s + n)) for s, n in zip(start, shape))


def _usable(a, sl):
    # POST support is a supervised-training target availability guard, never an
    # inference condition. Candidate positions themselves are PRE-defined.
    return bool(a["post_support"][sl].all() and a["pre_foreground"][sl].mean() >= 0.5)


def _complete(rows, start, shape):
    start = np.asarray(start)
    return [r for r in rows if r["small"] and np.all(r["lo"] >= start + 1)
            and np.all(r["hi"] <= start + shape - 1)]


def _patch(a, source, alias, start, shape):
    sl = _slice(start, shape)
    cc, components = _components(a["label"])
    complete = _complete(components, start, shape)
    masks = np.stack([(cc[sl] == r["index"]) for r in complete]) if complete else np.zeros((0, *shape), bool)
    coarse = ndimage.distance_transform_edt(~np.isin(a["pre_label"], (1, 3))) <= 3.0
    coarse = ndimage.gaussian_filter(coarse.astype(np.float32), sigma=2.0, mode="constant", cval=0)
    affine = np.asarray(a["frame_affine"], np.float64).copy()
    affine[:3, 3] += affine[:3, :3] @ np.asarray(start)[::-1]
    valid = a["pre_foreground"][sl] & a["post_support"][sl]
    metadata = [{"voxels": int(r["voxels"]), "bbox_zyx_mm": (r["hi"] - r["lo"]).tolist(),
                 "single_voxel": r["voxels"] == 1, "clinical_validity": "not independently adjudicated"}
                for r in complete]
    result = {"alias": alias, "pre": a["pre_image"][sl][None].astype(np.float32),
              "post": a["post_image"][sl][None].astype(np.float32),
              "label": a["label"][sl].astype(np.int64), "coarse": coarse[sl][None], "valid": valid,
              "patch_affine": affine, "source_affine": a["frame_affine"].copy(),
              "scenario_presence": float(alias == "P1"),
              "complete_small_components": metadata, "small_component_masks": masks,
              "small_complete_mask": masks.any(0) if len(masks) else np.zeros(tuple(shape), bool)}
    public = {"alias": alias, "patch_shape_zyx": shape.tolist(), "spacing_mm": [1.0] * 3,
              "valid_fraction": float(valid.mean()), "post_support_fraction": float(a["post_support"][sl].mean()),
              "pre_foreground_fraction": float(a["pre_foreground"][sl].mean()),
              "patch_id3_voxels": int((result["label"] == 3).sum()),
              "full_id3_components": len(components), "complete_small_components": metadata,
              "crop_cut_id3_components": sum(bool((cc[sl] == r["index"]).any())
                                             and not (np.all(r["lo"] >= start)
                                                      and np.all(r["hi"] <= start + shape)) for r in components),
              "label_provenance": "Existing official POST IDs0/2/3; ID1 absent; no cavity ground truth"}
    private = dict(source, alias=alias, start_zyx=list(start), patch_shape_zyx=shape.tolist())
    return result, public, private


def load_pilot_data(data_root, patch_shape=(16, 48, 48), *,
                    expected_split_sha256=SPLIT_SHA256_LF, expected_policy_sha256=POLICY_SHA256):
    """Return ``patches, summary, provenance``; keep provenance private/local.

    Positive: first sorted accepted TRAIN member with a complete 26-connected
    ID3 component whose whole-volume bbox is <3 mm in BOTH X and Y. Candidate
    component needs a one-voxel crop margin and PRE foreground at every voxel.
    Nearest PRE-centre candidate wins. Negative: lower-median PRE-core volume
    among full-volume ID3-negative subjects with a usable PRE candidate.
    """
    root = Path(data_root).resolve()
    shape = np.asarray(patch_shape)
    if shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape < 4):
        raise ValueError("patch_shape must contain three integer extents >=4")
    members, hashes = _roster(root, expected_split_sha256, expected_policy_sha256)
    positive, negatives = None, []
    for rank, member in enumerate(members, 1):
        a, source = _arrays(root, member, hashes["split_sha256_lf"])
        candidates, core = _candidates(a["pre_label"], shape)
        cc, rows = _components(a["label"])
        if rows and positive is None:
            for start in candidates:
                sl = _slice(start, shape)
                complete = _complete(rows, start, shape)
                if (_usable(a, sl) and complete
                        and all(a["pre_foreground"][cc == r["index"]].all() for r in complete)):
                    positive = (rank, member, start)
                    break
        elif not rows:
            usable = [start for start in candidates if _usable(a, _slice(start, shape))]
            if usable:
                negatives.append((int(core.sum()), rank, member, usable[0]))
    if positive is None or not negatives:
        raise ValueError("No eligible accepted TRAIN positive/negative pair; no fabricated fallback")
    negatives.sort()
    _, _, neg_member, neg_start = negatives[(len(negatives) - 1) // 2]
    patches, public, private = [], [], []
    for alias, member, start in (("P1", positive[1], positive[2]), ("N1", neg_member, neg_start)):
        a, source = _arrays(root, member, hashes["split_sha256_lf"])
        patch, summary, provenance = _patch(a, source, alias, np.asarray(start), shape)
        patches.append(patch)
        public.append(summary)
        private.append(provenance)
    summary = {"accepted_train_count": len(members), "patches": public,
               "selection": "Target-informed TRAIN capacity sampling among PRE-defined crops; not deployable localization",
               "coarse_rule": "PRE IDs1/3 Euclidean dilation3mm then Gaussian sigma2mm in full frame; no POST condition",
               "small_rule": "Whole-volume26-connected component bboxX<3mm and bboxY<3mm; one-voxel crop margin"}
    return {"patches": patches, "summary": summary, "provenance": dict(hashes, selected=private)}
