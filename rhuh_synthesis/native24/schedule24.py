"""The fixed TRAIN24 pair schedule (contract §4.1).

``numpy.random.Generator(PCG64(2026))`` makes exactly 100 consecutive permutations of the 24 sorted aliases;
consecutive positions of one permutation form one update's two microbatches. No regrouping by size or label, no
reseeding after a resume: the run stores the 1,200 pairs and their SHA-256, and a resume reads them back.
The names of the draws never contain B6 or B7.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np


class ScheduleError(ValueError):
    """The schedule differs from the pinned one (another NumPy stream, another roster or an edited list)."""


def make(aliases, seed=2026, epochs=100):
    aliases = list(aliases)
    if len(aliases) % 2:
        raise ScheduleError("An even roster is needed for pairs")
    gen = np.random.Generator(np.random.PCG64(int(seed)))
    pairs = []
    for _ in range(int(epochs)):
        order = gen.permutation(len(aliases))
        pairs += [[aliases[int(order[i])], aliases[int(order[i + 1])]] for i in range(0, len(aliases), 2)]
    return pairs


def digest(pairs):
    return hashlib.sha256(json.dumps([list(p) for p in pairs], separators=(",", ":")).encode()).hexdigest()


def counts(pairs, large, positive):
    large, positive = set(large), set(positive)
    size = Counter(("L" if a in large else "S") + ("L" if b in large else "S") for a, b in pairs)
    pos = Counter(str(int(a in positive) + int(b in positive)) for a, b in pairs)
    visits = Counter(a for p in pairs for a in p)
    return {"pairs_by_size": {k: size.get(k, 0) for k in ("SS", "LS", "SL", "LL")},
            "positives_per_step": {k: pos.get(k, 0) for k in ("0", "1", "2")},
            "visits": dict(sorted(visits.items())),
            "positive_visits": sum(n for a, n in visits.items() if a in positive),
            "negative_visits": sum(n for a, n in visits.items() if a not in positive)}


def verify(pairs, train, aliases, large, positive):
    """Every check of contract §4.1 on the realised schedule; returns the record stored with the run."""
    if len(pairs) != train["updates"] or any(len(p) != 2 or p[0] == p[1] for p in pairs):
        raise ScheduleError(f"Expected {train['updates']} pairs of two different people")
    per_epoch = len(aliases) // 2
    for e in range(train["epochs"]):
        block = [a for p in pairs[e * per_epoch:(e + 1) * per_epoch] for a in p]
        if sorted(block) != sorted(aliases):
            raise ScheduleError(f"Epoch {e + 1} is not a permutation of the 24 people")
    got = digest(pairs)
    if got != train["schedule_sha256"]:
        raise ScheduleError(f"Schedule SHA-256 {got} != pinned {train['schedule_sha256']} "
                            f"(NumPy {np.__version__}; pinned with {train['numpy_reference']})")
    c = counts(pairs, large, positive)
    if (c["pairs_by_size"] != train["pairs_by_size"] or c["positives_per_step"] != train["positives_per_step"]
            or set(c["visits"].values()) != {train["visits"]} or c["positive_visits"] != train["positive_visits"]
            or c["negative_visits"] != train["negative_visits"]):
        raise ScheduleError(f"Schedule counts differ from the locked table: {c}")
    return {"pairs": [list(p) for p in pairs], "sha256": got, "numpy": np.__version__, **c}


def build(aliases, train, large, positive):
    return verify(make(aliases, train["seed"], train["epochs"]), train, aliases, large, positive)


def check_resume(stored, train, aliases, large, positive):
    """A resume reads the stored list. It must still pass every check; never draw a new permutation."""
    record = verify(stored["pairs"], train, aliases, large, positive)
    if stored.get("sha256") != record["sha256"]:
        raise ScheduleError("Stored schedule record and list disagree")
    return record
