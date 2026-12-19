"""EXP032 summaries. Read completed decisions only, with a separate optional pass for EXP031."""
from __future__ import annotations

import re
from pathlib import Path

from ..msf3d import run as R
from ..msf3d import vae031_report as stats
from ..msf3d import vae031_run as V
from ..msf3d import vae_fit as fit

ARMS = ("HR_FOCAL", "HR_ASL", "HR_TVERSKY")
CONTROLS = ("HR_A0", "HR_A1")


def _schedule(roles):
    return fit.update_schedule(roles["FIT22"], 8, seed=2026)


def _history(folder, roles):
    records = V.get(folder / "history.json")
    order = _schedule(roles)
    if len(records) != len(order):
        raise R.IntegrityError(f"{folder.name}: incomplete training history")
    draws = []
    for rec, (step, _, alias) in zip(records, order, strict=True):
        if (rec["arm"] != folder.name or rec["update"] != step or rec["alias"] != alias
                or rec["steps"] != 1 or alias not in roles["FIT22"]):
            raise R.IntegrityError(f"{folder.name}: training schedule mismatch at update {step}")
        for name in ("pre", "post", "mask"):
            xi = rec["rows"][name]["xi_sha256"]
            if not re.fullmatch("[a-f0-9]{64}", xi):
                raise R.IntegrityError(f"{folder.name}: malformed posterior hash")
            draws.append(xi)
    return R.config_sha256(draws), {
        "updates": len(records),
        "mean_grad_norm": stats._mean(r["grad_norm"] for r in records),
        "clip_fraction": stats._mean(r["clipped"] for r in records),
    }


def _load(root, meta, arm):
    folder = root / arm
    decision = V.get(folder / "decision.json")
    identity = {**meta, "arm": arm}
    state = decision["state_sha256"]
    if (decision["identity"] != identity or not re.fullmatch("[a-f0-9]{64}", state)
            or V.get(folder / "identity.json") != {**identity, "state_sha256": state}):
        raise R.IntegrityError(f"{arm}: decision, identity or model digest mismatch")
    tables = decision["tables"]
    if set(tables) != set(V.MODES) or set(decision["gates"]) != set(V.MODES):
        raise R.IntegrityError(f"{arm}: incomplete posterior modes")
    roles = meta["roles"]
    aliases = set(roles["FIT22"] + roles["CHECK2"])
    for mode, rows in tables.items():
        if (len(rows) != 24 or {r["alias"] for r in rows} != aliases or sum(r["positive"] for r in rows) != 7
                or sum(len(r["pieces"]) for r in rows) != 14):
            raise R.IntegrityError(f"{arm}/{mode}: unexpected cohort or component count")
        p1 = next(r for r in rows if r["alias"] == roles["pilot"]["P1"])
        if set(p1.get("landmarks", {}).get("pieces", {})) != {"3", "41"}:
            raise R.IntegrityError(f"{arm}/{mode}: missing P1 pieces")
    expected = V.mx.codec_decision(V.RGB, V.RGB, decision["format"], decision["gates"])
    if decision["decision"] != expected:
        raise R.IntegrityError(f"{arm}: decision and gate results disagree")
    xi, training = _history(folder, roles)
    return decision, xi, training


def _devices(root, meta, arms):
    names = set()
    crossed = False
    for path in (root / "sessions").glob("*.json"):
        session = V.get(path)
        if session["design"] != meta["design"]:
            raise R.IntegrityError("Session from another design")
        if set(arms).intersection(session["arms"]):
            names.add(session["device"])
            crossed |= bool(session.get("cross_device"))
    return sorted(names), crossed


def _extras(dest, modes, roles):
    for mode, rows in modes.items():
        p1 = next(r for r in rows if r["alias"] == roles["pilot"]["P1"])
        dest[mode]["P1_landmarks"] = p1["landmarks"]["pieces"]
        for name in ("FIT22", "CHECK2", "pooled"):
            group = rows if name == "pooled" else [r for r in rows if r["alias"] in roles[name]]
            for key in ("original", "decoded", "ratio"):
                dest[mode][name]["edge_" + key] = stats._mean(r["image"]["edge_blur"][key] for r in group)


def _compare(tables, baseline):
    pairs = {}
    for arm, modes in tables.items():
        pair = pairs[arm + "-HR_A0"] = {}
        for mode, rows in modes.items():
            a = {r["alias"]: r for r in rows}
            b = {r["alias"]: r for r in baseline[mode]}
            pair[mode] = {
                "id3_dice": stats._paired(a, b, stats._dice),
                "image_mae_valid": stats._paired(a, b, lambda r: r["image"]["mae_valid"]),
                "fp": stats._paired(a, b, lambda r: r["counts"]["fp"]),
                "fn": stats._paired(a, b, lambda r: r["counts"]["fn"]),
                "z_mae": stats._paired(a, b, lambda r: r["image"]["z_mae"]),
                "edge_ratio": stats._paired(a, b, lambda r: r["image"]["edge_blur"]["ratio"]),
            }
    return pairs


def report(root, digest, *, controls=None, parent_digest=None):
    """Single writer in EXP032. A final decision.json commits an arm for comparison.

    Partial checkpoints, control run summaries and image volumes are never opened.
    A different set of completed arms or devices creates a new immutable report.
    """
    root = Path(root).resolve()
    completed = [arm for arm in ARMS if (root / arm / "decision.json").is_file()]
    result = {"arms": {}, "controls": {}, "decisions": {}, "paired": {}, "training": {},
              "not_completed": [a for a in ARMS if a not in completed], "devices": {}, "warnings": [],
              "controls_missing": list(CONTROLS) if controls is not None else []}
    if not completed:
        print("No completed EXP032 arms. A profile alone has no reconstruction scores.")
        return result
    meta = V.get(root / "run.json")
    if (meta["experiment"] != "EXP-2026-032" or meta["version"] != "hr_ret_aux_r1"
            or meta["design"] != digest):
        raise R.IntegrityError("Wrong EXP032 run")
    roles = meta["roles"]
    if (len(roles["FIT22"]) != 22 or len(roles["CHECK2"]) != 2 or
            set(roles["pilot"].values()) != set(roles["CHECK2"])):
        raise R.IntegrityError("Invalid TRAIN roles")
    groups = [(root, meta, completed)]
    if controls is not None:
        ref = Path(controls).resolve()
        if ref == root or ref in root.parents or root in ref.parents:
            raise R.IntegrityError("Use separate EXP031 and EXP032 run directories")
        available = [arm for arm in CONTROLS if (ref / arm / "decision.json").is_file()]
        result["controls_missing"] = [arm for arm in CONTROLS if arm not in available]
        if available:
            old = V.get(ref / "run.json")
            if (not parent_digest or old["experiment"] != "EXP-2026-031" or old["version"] != "vae_xy_z_r1_1"
                    or old["design"] != parent_digest
                    or any(old[k] != meta[k] for k in ("cohort", "roles", "source"))):
                raise R.IntegrityError("Unmatched EXP031 design, cohort, roles or source")
            groups.append((ref, old, available))

    draws = set()
    cases, refs = {}, {}
    result["design"] = digest
    result["cohort"] = meta["cohort"]
    result["state_sha256"] = {}
    crossed = False
    for folder, run, arms in groups:
        names, changed = _devices(folder, run, arms)
        result["devices"][run["experiment"]] = names
        crossed |= changed
        for arm in arms:
            entry, xi, training = _load(folder, run, arm)
            draws.add(xi)
            if len(draws) > 1:
                raise R.IntegrityError(f"{arm}: unequal posterior training draws")
            result["training"][arm] = training
            result["state_sha256"][arm] = entry["state_sha256"]
            result["decisions"][arm] = entry["decision"]
            (cases if arm in ARMS else refs)[arm] = entry["tables"]
    result["draws_sha256"] = next(iter(draws))
    if crossed or len({n for names in result["devices"].values() for n in names}) > 1:
        result["warnings"].append("CROSS_DEVICE")
    for key, tables in (("arms", cases), ("controls", refs)):
        summary = stats.summarize(tables, roles)
        result[key] = summary["arms"]
        result["bootstrap"] = summary["bootstrap"]
        for arm, modes in tables.items():
            _extras(result[key][arm], modes, roles)
    if "HR_A0" in refs:
        result["paired"] = _compare(cases, refs["HR_A0"])
    elif controls is not None:
        result["warnings"].append("HR_A0_NOT_COMPLETE")
    prefix = "comparison" if controls is not None else "summary"
    path = root / f"{prefix}_{R.config_sha256(result)[:16]}.json"
    V.put(path, result)
    print("EXP032", path)
    for name, modes in {**result["arms"], **result["controls"]}.items():
        row = modes["mean"]["pooled"]
        print(name, result["decisions"][name]["decision"],
              {k: row[k] for k in ("id3_dice", "matched", "fp", "fn", "image_mae_valid", "edge_ratio")})
    for name, modes in result["paired"].items():
        print(name, "paired ID3 Dice difference at posterior mean", modes["mean"]["id3_dice"])
    print("Pending EXP032 arms", result["not_completed"], "missing requested controls", result["controls_missing"])
    if result["warnings"]:
        print("Warnings", result["warnings"])
    return result
