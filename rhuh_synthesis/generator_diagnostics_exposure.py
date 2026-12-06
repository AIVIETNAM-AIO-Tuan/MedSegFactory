"""Per-slice sampling exposure of K1 and I12, replayed on the CPU (EXP-2026-014-A1-GENERATOR-DIAGNOSTICS).

Both stages drew slices with ``training.SliceSampler`` (I12 through ``ExposureSampler``, whose draws
are the same) from seed 2026 and the same pools: per patient, slices whose crop-grid label holds
ID 3 ("positive") or not. K1 drew 20000 slices; I12 restarted the same seed and drew 10000, so its
draws are the first 10000 of the same sequence. Each stage is checked against its own record:
K1 by its per-patient pool counts (its record has no digest), I12 by ``draws_sha256`` and the
draw/flag/pool/rET part of ``exposure_tally``. A stage that does not match is UNKNOWN and its
per-slice counts are None, never 0.

A count is the number of times a slice was drawn for the loss in that stage. It is not how often
the model "saw" the slice in its life: the MedSegFactory checkpoint has its own history before K1.
Patient keys stay aliases; export stems are only used to read K1's record and are never returned.
"""
import hashlib
import json

import numpy as np

from . import scaffold_conditioning as SC
from .representation import crop_forward, make_crop_map
from .training import SliceSampler

SEED, PROBABILITY, K1_DRAWS, I12_DRAWS = 2026, 0.5, 20000, 10000
GROUPS = ("0", "1-9", ">=10")
VERIFIED = {"K1": "VERIFIED_POOL_COUNTS", "I12": "VERIFIED_DIGEST_AND_TALLY"}


def ret_pixels(arrays, *, crop_mm, out_px):
    """ID-3 crop-grid pixels per slice, as the I12 cache counts them (``to_working_grid`` label)."""
    crop = make_crop_map(arrays["pre_foreground"], crop_mm=crop_mm, out_px=out_px)
    grid = crop_forward(np.asarray(arrays["label"]), crop)
    return [int(value) for value in (grid == SC.RET_ID).sum(axis=(1, 2))]


def pools_of(ret_by_alias):
    """``scaffold_conditioning_experiment.pools_of`` from the per-slice rET pixel counts."""
    return {alias: {"positive": [z for z, value in enumerate(ret) if value > 0],
                    "negative": [z for z, value in enumerate(ret) if value == 0]}
            for alias, ret in ret_by_alias.items()}


def replay(pools, *, draws=K1_DRAWS, prefix=I12_DRAWS, seed=SEED, probability=PROBABILITY):
    """``(items, sha256 of the first prefix items)`` with ``text3d_gpu_run._DrawAudit``'s digest lines."""
    if prefix > draws:
        raise ValueError("The digest prefix cannot exceed the replayed draws")
    sampler = SliceSampler(pools, seed=seed, positive_pool_probability=probability)
    digest, items = hashlib.sha256(), []
    for number in range(draws):
        item = sampler.draw()
        items.append(item)
        if number < prefix:
            digest.update(json.dumps(item, separators=(",", ":")).encode() + b"\n")
    return items, digest.hexdigest()


def pool_counts(items, aliases):
    counts = {alias: {"positive": 0, "negative": 0} for alias in aliases}
    for alias, _z, name in items:
        counts[alias][name] += 1
    return counts


def check_k1(items, record_counts, key_of_alias):
    """Compare per-patient pool counts with K1's record (keyed by export stem, never returned)."""
    replayed = pool_counts(items, key_of_alias)
    matching = sum(replayed[alias] == {name: int(value) for name, value in record_counts.get(key, {}).items()}
                   for alias, key in key_of_alias.items())
    recorded = sum(int(value) for counts in record_counts.values() for value in counts.values())
    ok = (matching == len(key_of_alias) and len(record_counts) == len(key_of_alias)
          and recorded == len(items) == K1_DRAWS)
    return {"stage": "K1", "status": VERIFIED["K1"] if ok else "UNKNOWN",
            "patients_matching": int(matching), "patients": len(key_of_alias),
            "recorded_draws": recorded, "replayed_draws": len(items),
            "evidence": "per-patient positive/negative pool counts; K1's record has no draw digest",
            "reason": "" if ok else "K1 pool counts differ from the seed-2026 replay"}


def tally(items, ret_by_alias, flags):
    """The draw, flag, pool and rET part of ``ExposureSampler.tally`` (legacy p is not read)."""
    result = {"draws": 0, "by_flag": {"0": 0, "1": 0}, "by_pool": {"positive": 0, "negative": 0},
              "pixels": {"ret": 0}, "slices_with": {"ret": 0}}
    for alias, z, name in items:
        value = ret_by_alias[alias][z]
        result["draws"] += 1
        result["by_flag"][str(int(flags[alias]))] += 1
        result["by_pool"][name] += 1
        result["pixels"]["ret"] += int(value)
        result["slices_with"]["ret"] += int(value > 0)
    return result


def check_i12(items, digest, record, ret_by_alias, flags):
    """Compare the first 10000 replayed draws with I12's own training record."""
    recorded = record.get("exposure_tally") or {}
    part = {"draws": recorded.get("draws"), "by_flag": recorded.get("by_flag"), "by_pool": recorded.get("by_pool"),
            "pixels": {"ret": (recorded.get("pixels") or {}).get("ret")},
            "slices_with": {"ret": (recorded.get("slices_with") or {}).get("ret")}}
    checks = {"draws": record.get("draws") == len(items) == I12_DRAWS,
              "draws_sha256": record.get("draws_sha256") == digest,
              "tally_draws_flags_pools_ret": part == tally(items, ret_by_alias, flags)}
    ok = all(checks.values())
    return {"stage": "I12", "status": VERIFIED["I12"] if ok else "UNKNOWN", "checks": checks,
            "replayed_draws": len(items), "recorded_draws": record.get("draws"),
            "cavity_ref_tally": "NOT_RECOMPUTED_LEGACY_P_NOT_READ",
            "evidence": "sha256 over the (alias, slice, pool) draws, as text3d_gpu_run._DrawAudit",
            "reason": "" if ok else "I12 draws/digest/tally differ from the seed-2026 replay"}


def group(count):
    if count is None:
        return "UNKNOWN"
    return "0" if count == 0 else "1-9" if count < 10 else ">=10"


def per_slice(items, alias, slices):
    counts = np.zeros(slices, int)
    for name, z, _pool in items:
        if name == alias:
            counts[z] += 1
    return counts


def slice_table(alias, k1_items, i12_items, statuses, *, ret_grid, ret_frame, family, regions):
    """One row per slice of one case: K1/I12 draws, fixed groups and rET presence (frame and grid)."""
    slices = len(ret_grid)
    known = {stage: statuses[stage]["status"] == VERIFIED[stage] for stage in ("K1", "I12")}
    k1 = per_slice(k1_items, alias, slices) if known["K1"] else None
    i12 = per_slice(i12_items, alias, slices) if known["I12"] else None
    in_F = regions["F"].any(axis=(1, 2))
    in_core = regions["core"].any(axis=(1, 2))
    rows = []
    for z in range(slices):
        a = None if k1 is None else int(k1[z])
        b = None if i12 is None else int(i12[z])
        rows.append({"case": alias, "z": z, "in_family_slab": family.zs.start <= z < family.zs.stop,
                     "in_F": bool(in_F[z]), "in_PRE_core": bool(in_core[z]),
                     "ret_grid_pixels": int(ret_grid[z]), "ret_frame_voxels": int(ret_frame[z]),
                     "real_ret_present": bool(ret_frame[z] > 0),
                     "k1_draws": a, "i12_draws": b, "k1_group": group(a), "i12_group": group(b),
                     "k1_plus_i12_draws": None if a is None or b is None else a + b})
    return rows


def group_summary(rows, *, where="in_F"):
    """Slice counts per stage x group x rET presence among rows with ``where``; UNKNOWN stays its own group."""
    result = {}
    for stage in ("k1", "i12"):
        table = {}
        for row in rows:
            if not row[where]:
                continue
            key = f"{row[stage + '_group']}|ret={int(row['real_ret_present'])}"
            table[key] = table.get(key, 0) + 1
        result[stage] = table
    draws = [row["k1_plus_i12_draws"] for row in rows if row[where] and row["k1_plus_i12_draws"] is not None]
    result["k1_plus_i12_min_median_max"] = ([int(min(draws)), float(np.median(draws)), int(max(draws))]
                                            if draws else None)
    result["slices"] = sum(bool(row[where]) for row in rows)
    result["denominator"] = where
    return result
