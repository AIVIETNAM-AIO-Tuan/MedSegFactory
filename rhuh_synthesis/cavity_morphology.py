"""Axis 1 of the agreed metric set (researcher, 2026-12-10): the cavity's appearance against REAL post-op scans.

Descriptive readouts for card EXP-2026-017 (§Frozen evaluation, "Mô tả thêm"); no threshold and no decision.
The same rule applies to real and generated slabs. It is ported from the exploratory script of 2026-12-10
(``data/EXP-2026-016_k1_skeleton_r1_analysis_20261210/morphology_axis1.py``, local only) without changing a
definition. Distances use the physical spacing, which on the export's 1 mm isotropic frames equals the script's
voxel balls.

On one slab:
- f = (I - mu) / (brain - mu). A real scan uses its own level (``real_level``: mu = ``scaffold.fill_value`` of the
  post-op image over the post-op foreground, brain = the median over that foreground). A generated slab uses the
  run's PRE level.
- K = the pre-op core (IDs 1 and 3) within the foreground. Below ``MIN_VOXELS`` the slab is NA.
- The cavity proxy is the set of voxels with f < ``DARK_F`` within ``SEARCH_MM`` of K, in the 26-connected
  components that touch K. It is a dark-region proxy, not an expert cavity label. When it holds fewer than
  ``MIN_VOXELS`` voxels, only ``cavity_over_K`` is reported.
- The readouts are:
  - ``cavity_over_K``;
  - the cavity's median f, IQR and share below 0;
  - ``edge``: the mean |grad f| on the cavity's inner boundary (6-connected) over the median |grad f| of the
    other foreground voxels. Gradients are 3D central differences over the spacing, used only where all six
    neighbours are foreground;
  - the rim (0-3 mm outside the cavity): median f and share above ``BRIGHT_F``;
  - within 5 mm: the count and volume (ml) of bright 26-connected components above ``BRIGHT_F``;
  - the median f at 3-10 mm.

The reference is the accepted RHUH training roster: ``e_series.rhuh_training_members`` within ``export_v1/train``,
24 cases, the roster K1 learned from. Each case is scored on its 12-slice slab with the largest pre-op core
(``choose_slab``). Real scans use their own level and are not VAE round trips. Patient IDs are never returned.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from .controls import frame_spacing
from .localized_wiring import choose_slab
from .scaffold import core_mask, fill_value
from .skeleton_geometry import dilate_mm

DARK_F, BRIGHT_F = 0.5, 1.5
SEARCH_MM, RIM_MM, NEAR_MM, PERI_MM = 10.0, 3.0, 5.0, 10.0
MIN_VOXELS, SLAB_SLICES, REFERENCE_SIZE = 30, 12, 24
MEASURES = ("cavity_over_K", "cavity_median_f", "cavity_iqr_f", "cavity_below0", "edge", "rim_median_f",
            "rim_bright", "near_bright_count", "near_bright_ml", "peri_median_f")
REAL_KEYS = ("pre_label", "post_image", "post_foreground", "frame_affine")
FULL = ndimage.generate_binary_structure(3, 3)
CROSS = ndimage.generate_binary_structure(3, 1)


def real_level(image, foreground):
    """``(mu, brain)`` of a real scan over its own foreground."""
    foreground = np.asarray(foreground, bool)
    return fill_value(image, foreground), float(np.median(np.asarray(image, np.float64)[foreground]))


def _median(values):
    return float(np.median(values)) if values.size else None


def cavity_measures(f, K, foreground, spacing):
    """The axis-1 readouts of one slab, or None when K holds fewer than ``MIN_VOXELS`` foreground voxels.

    ``f`` is the slab in f units; values outside ``foreground`` are ignored and those inside must be finite.
    ``K`` and ``foreground`` are boolean masks of the same shape. ``spacing`` is ``(z, y, x)`` in mm.
    """
    fg = np.asarray(foreground, bool)
    f = np.asarray(f, np.float32)
    K = np.asarray(K, bool)
    if f.shape != fg.shape or K.shape != fg.shape:
        raise ValueError(f"Shapes differ: f {f.shape}, K {K.shape}, foreground {fg.shape}")
    if not np.isfinite(f[fg]).all():
        raise ValueError("f is not finite in the foreground")
    K = K & fg
    if K.sum() < MIN_VOXELS:
        return None
    f = np.where(fg, f, np.float32(0.0))  # outside values never enter a readout or an interior gradient
    dark = (f < DARK_F) & dilate_mm(K, SEARCH_MM, spacing) & fg
    labels, n = ndimage.label(dark, structure=FULL)
    keep = np.unique(labels[dark & K])
    cavity = np.isin(labels, keep[keep > 0]) if n else np.zeros(dark.shape, bool)
    out = {"cavity_over_K": float(cavity.sum() / K.sum())}
    if cavity.sum() < MIN_VOXELS:
        return out
    values = f[cavity]
    q1, q3 = np.percentile(values, [25, 75])
    grad = np.sqrt(sum(g * g for g in np.gradient(f, *(float(s) for s in spacing))))
    usable = fg & ndimage.binary_erosion(fg, structure=CROSS)  # all six neighbours in the foreground
    shell = cavity & ~ndimage.binary_erosion(cavity, structure=CROSS) & usable
    baseline = _median(grad[usable & ~cavity])
    rim = dilate_mm(cavity, RIM_MM, spacing) & ~cavity & fg
    near = dilate_mm(cavity, NEAR_MM, spacing) & ~cavity & fg
    peri = dilate_mm(cavity, PERI_MM, spacing) & ~dilate_mm(cavity, RIM_MM, spacing) & fg
    bright = (f > BRIGHT_F) & near
    _, pieces = ndimage.label(bright, structure=FULL)
    out.update({
        "cavity_median_f": float(np.median(values)), "cavity_iqr_f": float(q3 - q1),
        "cavity_below0": float(np.mean(values < 0)),
        "edge": float(grad[shell].mean() / baseline) if shell.any() and baseline else None,
        "rim_median_f": _median(f[rim]), "rim_bright": float(np.mean(f[rim] > BRIGHT_F)) if rim.any() else None,
        "near_bright_count": int(pieces), "near_bright_ml": float(bright.sum()) * float(np.prod(spacing)) / 1000.0,
        "peri_median_f": _median(f[peri])})
    return out


def real_measures(arrays, slices=SLAB_SLICES):
    """Axis 1 on a real post-op scan: the slab with the largest pre-op core, the scan's own level."""
    pre_label = np.asarray(arrays["pre_label"])
    start, _ = choose_slab(pre_label, slices)
    zs = slice(start, start + slices)
    mu, brain = real_level(arrays["post_image"], arrays["post_foreground"])
    f = (np.asarray(arrays["post_image"], np.float32)[zs] - mu) / (brain - mu)
    fg = np.asarray(arrays["post_foreground"], bool)[zs]
    return cavity_measures(f, core_mask(pre_label)[zs], fg, frame_spacing(arrays["frame_affine"]))


def describe(values):
    """n, median, P5, P95, min, max and the values (None dropped), or ``{"n": 0}``."""
    v = np.array([x for x in values if x is not None], float)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p5": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max()), "values": v.tolist()}


def _lf_sha256(path):
    """SHA-256 of a text file with LF line ends (the split checksum convention)."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()


def reference_roster(export_v1, split, policy, *, size=None):
    """``[(name, path)]`` of the accepted RHUH training roster in ``export_v1/train``, in name order (K1's roster).

    Refuses an unfrozen policy, a held-out patient in ``export_v1/train`` and a roster of any size but ``size``
    (default ``REFERENCE_SIZE``).
    """
    from .e_series import rhuh_training_members

    size = REFERENCE_SIZE if size is None else int(size)

    members = rhuh_training_members(split, policy)
    files = {p.stem: p for p in (Path(export_v1) / "train").glob("*.npz")}
    held_out = set(split["roles"]["val"]["patients"]) | set(split["roles"]["test"]["patients"])
    if set(files) & held_out:
        raise ValueError("A held-out patient is in export_v1/train")
    roster = [(name, files[name]) for name in members if name in files]
    if len(roster) != size:
        raise ValueError(f"The accepted roster in the export has {len(roster)} cases, not {size}")
    return roster


def reference_table(export_v1, split_path, policy_path, *, size=None):
    """Axis 1 on the accepted roster: per measure, ``describe`` over the cases, with the sources' hashes.

    Only ``REAL_KEYS`` are loaded. The record holds the split checksum (LF), the policy hash and each source file's
    SHA-256 by rank, never a patient ID.
    """
    from .manifest import file_sha256

    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    rows, hashes = [], []
    for _, path in reference_roster(export_v1, split, policy, size=size):
        hashes.append(file_sha256(path))
        with np.load(path) as data:
            rows.append(real_measures({key: data[key] for key in REAL_KEYS}))
    return {"cohort": "RHUH train, accepted roster (K1's)", "size": len(rows),
            "na_cases": int(sum(row is None for row in rows)),
            "measures": {key: describe([row.get(key) if row else None for row in rows]) for key in MEASURES},
            "split_sha256_lf": _lf_sha256(split_path), "policy_sha256": file_sha256(policy_path),
            "source_sha256_by_rank": hashes, "loaded_keys": list(REAL_KEYS),
            "rule": {"dark_f": DARK_F, "bright_f": BRIGHT_F, "search_mm": SEARCH_MM, "rim_mm": RIM_MM,
                     "near_mm": NEAR_MM, "peri_mm": PERI_MM, "min_voxels": MIN_VOXELS, "slab_slices": SLAB_SLICES}}


def place(value, measure):
    """``(percentile, outside P5-P95)`` of ``value`` among a reference measure's values; ``(None, None)`` if NA."""
    if value is None or not measure.get("n"):
        return None, None
    percentile = float(stats.percentileofscore(measure["values"], value, kind="mean"))
    return percentile, bool(value < measure["p5"] or value > measure["p95"])


def seed_mean(per_seed, reference):
    """The seed mean of each measure (seeds with a value only), placed in the reference.

    ``per_seed`` maps a seed to its ``cavity_measures`` (None = NA). Returns ``{"mean", "seeds", "percentile",
    "outside_p5_p95"}``; ``seeds`` counts the seeds with a value for each measure.
    """
    mean, seeds, percentile, outside = {}, {}, {}, []
    for key in MEASURES:
        values = [m[key] for m in per_seed.values() if m and m.get(key) is not None]
        seeds[key] = len(values)
        if not values:
            continue
        mean[key] = float(np.mean(values))
        percentile[key], out = place(mean[key], reference["measures"][key])
        if out:
            outside.append(key)
    return {"mean": mean, "seeds": seeds, "percentile": percentile, "outside_p5_p95": outside}
