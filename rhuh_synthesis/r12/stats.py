"""Paired, person-level bootstrap of EXP043 §5.2 (also used by EXP044 §4).

Persons are the resampling unit; every seed, both h and both models of one person stay in one cluster (the caller
first averages within a person). Resampling is stratified by the person's stratum (7 positive / 17 negative), 5,000
draws, seed 2026, percentile 95% interval. A person whose value is NA is left out and the denominator is reported.
"""
from __future__ import annotations

import math

import numpy as np

DRAWS = 5000
SEED = 2026


def _finite(v):
    return v is not None and isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v))


def person_bootstrap(values, strata=None, *, draws=DRAWS, seed=SEED, level=0.95):
    """``values`` {person: number or None}; ``strata`` {person: key}. Returns mean, CI, n, NA count."""
    people = sorted(p for p, v in values.items() if _finite(v))
    missing = sorted(p for p, v in values.items() if not _finite(v))
    out = {"n": len(people), "na": len(missing), "na_people": missing, "draws": draws, "seed": seed}
    if not people:
        return {**out, "mean": None, "lo": None, "hi": None}
    x = np.array([float(values[p]) for p in people])
    out["mean"] = float(x.mean())
    if len(people) < 2:
        return {**out, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    groups = {}
    for i, p in enumerate(people):
        groups.setdefault(None if strata is None else strata[p], []).append(i)
    total = np.zeros(draws)
    for key in sorted(groups, key=str):
        idx = np.asarray(groups[key])
        pick = rng.integers(0, len(idx), size=(draws, len(idx)))
        total += x[idx[pick]].sum(axis=1)
    means = total / len(people)
    a = (1 - level) / 2
    out["lo"], out["hi"] = (float(v) for v in np.quantile(means, (a, 1 - a)))
    out["strata"] = {str(k): len(v) for k, v in groups.items()}
    return out


def improved(values, *, lower_is_better=True):
    """How many persons improved (strictly) and the denominator."""
    good = [v for v in values.values() if _finite(v)]
    hits = sum((v < 0) if lower_is_better else (v > 0) for v in good)
    return {"improved": int(hits), "n": len(good)}


def describe(values):
    good = np.array([float(v) for v in values.values() if _finite(v)])
    if not good.size:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {"n": int(good.size), "mean": float(good.mean()), "sd": float(good.std(ddof=1)) if good.size > 1 else None,
            "min": float(good.min()), "max": float(good.max())}
