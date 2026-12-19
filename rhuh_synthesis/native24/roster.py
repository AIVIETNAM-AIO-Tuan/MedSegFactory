"""TRAIN24 roster checks (contract §2, §4.1). Pseudonymous TR aliases only; never a source patient ID.

The order of the 24 aliases is lexicographic on the verified roster, before mapping P1/N1. P1/N1 are history
aliases of the two CHECK2 people (a one-to-one table, never the source ID): they name the fixed D1 probe and the
sampling noise of those two people so B6/B7 stay comparable with B5's six P1/N1 pairs when the noise hashes match.
Every training draw uses the canonical TR alias.
"""
from __future__ import annotations

import re

TR = re.compile(r"TR\d{2}")


class RosterError(ValueError):
    """The roster, its roles or its per-case facts differ from the frozen TRAIN24 lock."""


def ordered(aliases, size=24):
    names = sorted(aliases)
    if len(names) != size or len(set(names)) != size or not all(TR.fullmatch(a) for a in names):
        raise RosterError(f"Expected {size} unique TRxx aliases, got {len(names)} ({len(set(names))} unique)")
    return tuple(names)


def history(alias, science):
    return science["data"]["history_alias"].get(alias, alias)


def canonical(name, science):
    """TR alias of a history alias (P1 -> TR09); a TR alias maps to itself."""
    inverse = {v: k for k, v in science["data"]["history_alias"].items()}
    return inverse.get(name, name)


def check_roles(aliases, roles, science):
    """FIT22 and CHECK2 are disjoint and cover the 24; CHECK2 are exactly the P1/N1 people (contract §2)."""
    data = science["data"]
    fit, check = set(roles.get("FIT22", ())), set(roles.get("CHECK2", ()))
    if len(fit) != data["fit22"] or len(check) != data["check2"] or fit & check or fit | check != set(aliases):
        raise RosterError("FIT22/CHECK2 must be disjoint groups of 22 and 2 covering exactly the 24 TRAIN people")
    pilot = dict(roles.get("pilot", {}))
    expected = {v: k for k, v in data["history_alias"].items()}
    if pilot != expected or set(pilot.values()) != check:
        raise RosterError(f"P1/N1 must be the two CHECK2 people {sorted(check)} as locked; got {pilot}")
    return True


def check_facts(facts, science):
    """``facts[alias] = {"positive": bool, "large": bool, "pieces": int}`` from the data; compare with the lock.

    A difference stops before training: the counts must be reported against the locked baseline first."""
    data = science["data"]
    positive = sorted(a for a, f in facts.items() if f["positive"])
    large = sorted(a for a, f in facts.items() if f["large"])
    pieces = sum(int(f["pieces"]) for f in facts.values())
    problems = []
    if positive != data["positive"]:
        problems.append(f"positive cases {positive} != locked {data['positive']}")
    if large != data["large"]:
        problems.append(f"large frames {large} != locked {data['large']}")
    if pieces != data["pieces"]:
        problems.append(f"{pieces} ID3 pieces != locked {data['pieces']}")
    if problems:
        raise RosterError("; ".join(problems))
    return {"positive": len(positive), "negative": len(facts) - len(positive), "large": len(large),
            "small": len(facts) - len(large), "pieces": pieces}
