"""TRAIN24 only. PRE determines every edit support, tile and K1 invocation."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .k1_pre_scenario import build_pre_geometry, read_train_reference, split_pre_bundle
from .msf3d import cohort


def log(message):
    print(f"[K1r] {message}", flush=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cut(origin, tile):
    return tuple(slice(int(lo), int(lo + n)) for lo, n in zip(origin, tile))


@dataclass(frozen=True)
class Inputs:
    """All voxel arrays are ZYX. No label or POST field is accessible through this object."""
    alias: str
    pre: np.ndarray
    base: np.ndarray
    coverage: np.ndarray
    core: np.ndarray
    edit: np.ndarray
    alpha: np.ndarray
    tiles: np.ndarray
    affine: np.ndarray

    def channels(self, sl):
        return np.stack([a[sl] for a in (self.base, self.pre, self.core, self.alpha)]).astype(np.float32)


@dataclass(frozen=True)
class Target:
    post: np.ndarray
    label: np.ndarray
    soft: np.ndarray
    valid: np.ndarray
    h: int
    ret_tiles: tuple


def _map(folder, name, value):
    path = folder / (name + ".npy")
    np.save(path, value, allow_pickle=False)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _pre(root, roster, alias):
    member = roster.member_of(alias)
    prefix = root / "export_v1" / "train" / member
    array, side = prefix.with_suffix(".npz"), prefix.with_suffix(".json")
    meta = json.loads(side.read_text(encoding="utf-8-sig"))
    if meta["split_sha256"] != roster.hashes["split_sha256_lf"]:
        raise ValueError(f"{alias} split mismatch")
    expected = meta["npz_sha256"]
    case, _ = split_pre_bundle(array, side, alias=alias, role="train", member=member, expected_sha256=expected)
    g = build_pre_geometry(case)
    if g.status != "READY" or not len(g.tiles):
        raise ValueError(f"{alias} geometry {g.stop_reasons}")
    return case, g, (array, side, member, expected)


def _target(g, paths, soft, tile, folder):
    array, side, member, sha = paths
    ref = read_train_reference(array, side, geometry=g, member=member, expected_sha256=sha)
    p = soft.bundle.p(soft.by_sha[sha])
    valid = g.arrays["A"] & ref.post_support
    f = g.arrays["F"]
    if (p.shape != f.shape or not (p >= 0.5).any() or (f & ~valid).any()
            or ((ref.label == 3) & ~ref.post_support).any()):
        raise ValueError(f"{g.alias} invalid target support or cavity proxy")
    ret = (ref.label == 3) & f
    hits = tuple(i for i, o in enumerate(g.tiles) if ret[cut(o, tile)].any())
    h = int((ref.label == 3).any())
    if h and not hits:
        raise ValueError(f"{g.alias} no supervised rET inside the PRE region")
    # POST support for evaluation includes observed ID3 even beyond the PRE foreground.
    return Target(_map(folder, "post", ref.post_image), _map(folder, "label", ref.label.astype(np.uint8)),
                  _map(folder, "soft", p.astype(np.float32)), _map(folder, "valid", ref.post_support), h, hits)


def load_cases(drive, local, cfg, base_for, *, soft_path=None, on_background=None):
    """base_for(pre_case, geometry) cannot see POST. Persist large volumes on ephemeral local disk."""
    root = Path(drive) / "synthesis" / "EXP-2026-001"
    roster = cohort.train_roster(root)
    soft = cohort.load_soft_cavity(soft_path or Path(drive) / "text3d_gpu_inputs_20261205_r1.zip", root)
    cases, targets, sources = {}, {}, {}
    tile = tuple(cfg["tile"])
    if tile != (16, 48, 48) or tuple(cfg["stride"]) != (8, 24, 24):
        raise ValueError("EXP022 tile/stride mismatch")
    log(f"Đã khóa {len(roster.aliases)} ca TRAIN · kiểm hình học và nền K1")
    started = time.monotonic()
    for i, alias in enumerate(roster.aliases, 1):
        folder = local / "volumes" / alias
        folder.mkdir(parents=True, exist_ok=True)
        case, g, paths = _pre(root, roster, alias)
        log(f"{i}/24 {alias} · {len(g.tiles)} tile · PRE đã khóa")
        base, coverage = base_for(case, g)
        f = g.arrays["F"]
        if (base.shape != f.shape or coverage.shape != f.shape or coverage.dtype != bool
                or not np.isfinite(base).all() or (f & ~coverage).any()
                or not np.array_equal(base[~coverage], case.pre_image[~coverage])):
            raise ValueError(f"{alias} invalid K1 base or coverage")
        x = Inputs(alias, _map(folder, "pre", case.pre_image), _map(folder, "base", base.astype(np.float32)),
                   _map(folder, "coverage", coverage), _map(folder, "core", g.arrays["K0"]),
                   _map(folder, "edit", f), _map(folder, "alpha", g.arrays["alpha"].astype(np.float32)),
                   g.tiles.copy(), case.frame_affine.copy())
        y = _target(g, paths, soft, tile, folder)
        cases[alias], targets[alias] = x, y
        if on_background is not None and alias in cfg["preview_cases"]:
            on_background(x, y)
        sources[alias] = [paths[-1], g.lock_sha256, hashlib.sha256(x.base).hexdigest(),
                          hashlib.sha256(x.coverage).hexdigest()]
        log(f"{alias} · ID3 trong F {int(((y.label == 3) & f).sum())}/{int((y.label == 3).sum())}"
            f" voxel · {len(y.ret_tiles)} tile có rET · thời gian chuẩn bị đã qua {(time.monotonic()-started)/60:.1f} phút")
        del case, g, base, coverage, f
    positives = sum(y.h for y in targets.values())
    if len(cases) != 24 or positives != 7:
        raise ValueError(f"Unexpected TRAIN cohort {len(cases)} cases, {positives} positives")
    log(f"Đủ 24/24 · {positives} dương, {24 - positives} âm · {sum(len(x.tiles) for x in cases.values())} tile")
    return cases, targets, digest([roster.record(), sources, cohort.SOFT_CAVITY_SHA256])


def schedule(cases, targets, cfg):
    """Deterministic round-robin permutations by stratum. Training tile bias never reaches sampling."""
    rng = np.random.default_rng(cfg["seed"])
    groups = [[a for a in sorted(cases) if targets[a].h == h] for h in (1, 0)]
    if not all(groups):
        raise ValueError("Need both positive and negative TRAIN cases")
    draws, queues = [], [[], []]
    for _ in range(cfg["updates"]):
        pair = []
        for group, queue in zip(groups, queues):
            if not queue:
                queue.extend(rng.permutation(group).tolist())
            a = queue.pop()
            target = targets[a]
            if target.h and rng.random() < cfg["oversample_fraction"]:
                tile = int(rng.choice(target.ret_tiles))
            else:
                tile = int(rng.integers(len(cases[a].tiles)))
            pair.append((a, tile))
        draws.append(pair)
    if {a for pair in draws for a, _ in pair} != set(cases):
        raise ValueError("Not every TRAIN person was scheduled")
    return draws
