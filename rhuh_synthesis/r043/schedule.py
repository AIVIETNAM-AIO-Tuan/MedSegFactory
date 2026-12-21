"""R1 training schedule and noise fields (card EXP043 §3.2, §4), fixed before the profile and recorded in full.

Schedule (seed 2026). 100 rounds; each round a permutation of the 24 people joined into 12 consecutive pairs = 12
updates, so 1,200 updates, 2 people × 4 slices = 8 pair-examples each, and pass k = round (0..99) for every person.
People with h = 1 (the 7 TRAIN positives): bit 0 of k turns the oracle detail on, bit 1 turns the ID3 pick on, so each
of the four combinations has exactly 25 passes; negatives never have either. Slices: a cyclic draw without
replacement over the person's F slices (model grid), reshuffled by its own generator when used up. A pick pass
replaces exactly one of the four slices by a slice of a 26-connected ID3 piece: pieces in turn, then the slices of the
piece in ascending z (INTERPRETATION of "luân phiên theo mảnh 26-kề rồi theo lát"; recorded), and the other three are
drawn from the cycle without repeating it when another choice exists. One t ~ U{0..999} and one noise seed per person
per update. Separate generators per purpose (pairs, slices, t, noise) so one never shifts another.

Noise fields: a standard normal [4, h, w] per (seed, person, stream, z) from a CPU generator seeded through
``numpy.random.SeedSequence``. A field is therefore independent of which slices are read, of the batch, of the device
and of the order of the sweep, and all scenarios of one person and seed share it (card §5.1).
"""
from __future__ import annotations

import numpy as np
import torch

from ..r12 import common as CM

VERSION = "r043-schedule-v1"
PURPOSE = {"pairs": 1, "slices": 2, "t": 3, "noise": 4}
STREAMS = {"image": 0, "label": 1}
PICK_RULE = "pieces in turn, then the slices of the piece in ascending z (lead's interpretation)"


def _rng(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]))


def alias_number(alias):
    CM.require(len(alias) == 4 and alias.startswith("TR") and 1 <= int(alias[2:]) <= 24, f"Bad alias {alias}")
    return int(alias[2:])


# -------------------------------------------------------------------------------------------- noise ----

def noise_seed(seed, alias, stream, z):
    """The 63-bit torch seed of one noise slice."""
    state = np.random.SeedSequence([int(seed), alias_number(alias), STREAMS[stream], int(z)]).generate_state(2)
    return int((int(state[0]) << 32 | int(state[1])) & ((1 << 63) - 1))


def noise_slice(seed, alias, stream, z, hw):
    gen = torch.Generator(device="cpu").manual_seed(noise_seed(seed, alias, stream, z))
    return torch.randn((4, int(hw[0]), int(hw[1])), generator=gen, dtype=torch.float32)


def noise_slices(seed, alias, stream, zs, hw):
    """[4, len(zs), h, w] (CPU float32)."""
    return torch.stack([noise_slice(seed, alias, stream, z, hw) for z in zs], dim=1)


# -------------------------------------------------------------------------------------------- slices ----

class SliceCycle:
    """Cyclic draw without replacement over one person's F slices; its own generator reshuffles each cycle."""

    def __init__(self, slices, rng):
        self.slices = sorted(int(s) for s in slices)
        CM.require(len(self.slices) >= 4 and len(set(self.slices)) == len(self.slices), "Too few F slices")
        self.rng = rng
        self.queue = []
        self.cycles = 0

    def _refill(self):
        self.queue.extend(int(s) for s in self.rng.permutation(self.slices))
        self.cycles += 1

    def draw(self, n, exclude=()):
        """``n`` distinct slices; slices in ``exclude`` stay at the front of the queue for a later pass."""
        skip = {int(s) for s in exclude}
        CM.require(len(set(self.slices) - skip) >= n, "Not enough distinct F slices for one pass")
        chosen, i = [], 0
        while len(chosen) < n:
            if i >= len(self.queue):
                self._refill()
            s = self.queue[i]
            if s in skip or s in chosen:
                i += 1
                continue
            chosen.append(s)
            del self.queue[i]
        return chosen


def build(aliases, positives, f_slices, pieces, cfg):
    """The full schedule. ``f_slices[alias]`` = model-grid z of the F slices; ``pieces[alias]`` = list of the
    26-connected ID3 pieces with their model-grid z inside F (positives only; target builder output)."""
    tr = cfg["train"]
    seed, rounds = int(tr["seed"]), int(tr["rounds"])
    aliases = list(aliases)
    CM.require(len(aliases) == 24 and len(set(aliases)) == 24, "The schedule needs the 24 TRAIN people")
    CM.require(tr["persons_per_update"] == 2 and tr["slices_per_person"] == 4, "Locked 2 people × 4 slices")
    positives = set(positives)
    pair_rng = _rng(seed, PURPOSE["pairs"])
    t_rng = _rng(seed, PURPOSE["t"])
    noise_rng = _rng(seed, PURPOSE["noise"])
    cycles = {a: SliceCycle(f_slices[a], _rng(seed, PURPOSE["slices"], alias_number(a))) for a in aliases}
    picks = {a: 0 for a in aliases}
    updates = []
    for r in range(rounds):
        order = [aliases[i] for i in pair_rng.permutation(len(aliases))]
        for j in range(len(aliases) // 2):
            people = []
            for alias in order[2 * j:2 * j + 2]:
                positive = alias in positives
                detail = positive and bool(r & (1 << int(tr["positive_detail_bit"])))
                pick = positive and bool(r & (1 << int(tr["positive_pick_bit"])))
                pick_slice = pick_piece = None
                if pick:
                    plist = [p for p in pieces[alias] if p["slices"]]
                    CM.require(plist, f"{alias}: a pick pass without an ID3 piece inside F")
                    c = picks[alias]
                    piece = plist[c % len(plist)]
                    pick_piece = int(piece["piece"])
                    pick_slice = int(piece["slices"][(c // len(plist)) % len(piece["slices"])])
                    CM.require(pick_slice in set(f_slices[alias]), f"{alias}: picked slice outside F")
                    picks[alias] += 1
                    slices = cycles[alias].draw(3, exclude=(pick_slice,)) + [pick_slice]
                else:
                    slices = cycles[alias].draw(4)
                people.append({"alias": alias, "pass": r, "h": int(positive), "detail": bool(detail),
                               "pick": bool(pick), "pick_piece": pick_piece, "pick_slice": pick_slice,
                               "slices": [int(s) for s in slices], "t": int(t_rng.integers(0, 1000)),
                               "noise_seed": int(noise_rng.integers(0, 2 ** 62))})
            updates.append({"update": len(updates), "round": r, "people": people})
    CM.require(len(updates) == int(tr["updates"]), "The schedule does not have the locked number of updates")
    plan = {"version": VERSION, "seed": seed, "pick_rule": PICK_RULE, "updates": updates}
    plan["sha256"] = CM.sha256_of({k: v for k, v in plan.items() if k != "sha256"})
    return plan


def check(plan, aliases, positives, cfg):
    """Counts of §4: 1,200 updates, 9,600 pair-examples, 400 slices and 100 passes per person, 25 per combination."""
    tr = cfg["train"]
    per = {a: {"passes": 0, "slices": 0, "combo": {}} for a in aliases}
    examples = 0
    for u in plan["updates"]:
        CM.require(len(u["people"]) == 2 and u["people"][0]["alias"] != u["people"][1]["alias"], "Bad pair")
        for p in u["people"]:
            CM.require(len(p["slices"]) == 4 and len(set(p["slices"])) == 4, "Each pass has 4 distinct slices")
            CM.require(0 <= p["t"] < 1000, "t outside 0..999")
            row = per[p["alias"]]
            row["passes"] += 1
            row["slices"] += 4
            key = f"{int(p['detail'])}{int(p['pick'])}"
            row["combo"][key] = row["combo"].get(key, 0) + 1
            examples += 4
    CM.require(len(plan["updates"]) == tr["updates"] and examples == tr["updates"] * tr["examples_per_update"],
               "Schedule totals differ from the card")
    for a, row in per.items():
        CM.require(row["passes"] == tr["rounds"] and row["slices"] == tr["slice_passes_per_person"],
                   f"{a}: {row['passes']} passes / {row['slices']} slices")
        if a in positives:
            CM.require(row["combo"] == {"00": 25, "10": 25, "01": 25, "11": 25}, f"{a}: combinations {row['combo']}")
        else:
            CM.require(row["combo"] == {"00": tr["rounds"]}, f"{a}: a negative with detail or pick")
    return {"updates": len(plan["updates"]), "examples": examples, "per_person": per}


def exposure(plan, id3_slices, pieces):
    """How often each ID3 piece was seen (any of the 4 slices touches it) and the share of ID3 slices, natural vs
    picked, per positive person."""
    rows = []
    for alias, plist in pieces.items():
        seen = {int(p["piece"]): 0 for p in plist}
        natural = picked = total = 0
        piece_slices = {int(p["piece"]): set(p["slices"]) for p in plist}
        has = set(id3_slices.get(alias, ()))
        for u in plan["updates"]:
            for p in u["people"]:
                if p["alias"] != alias:
                    continue
                total += 4
                for i, z in enumerate(p["slices"]):
                    if z in has:
                        if p["pick"] and i == 3:
                            picked += 1
                        else:
                            natural += 1
                for k, zs in piece_slices.items():
                    if zs & set(p["slices"]):
                        seen[k] += 1
        rows.append({"alias": alias, "slices": total, "id3_natural": natural, "id3_picked": picked,
                     "id3_share": (natural + picked) / total if total else None,
                     "pieces_seen": {str(k): v for k, v in seen.items()}})
    return rows
