"""Floors, effect labels, candidate freeze, seed check, bridge, replication statistics and the cause
ledger of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §6.3, §6.4, §12, §13).

Pure functions on metric rows; no model, image or threshold tuning. Thresholds come from the
versioned config and never from outputs. Labels are technical screening labels of a TRAIN
diagnostic, not clinical acceptability or statistical significance.

A trajectory ``unit`` is ``{"case", "arm", "init", "anchor", "seed", "status", "preserve_max", "rows"}``
whose rows carry ``view``, ``reference``, ``region`` and metric columns (``mae``, ``ssim3d``,
``grad_err_total``...).
"""
import math

import numpy as np

PRIMARY = ("mae", "ssim3d")
FLOOR_METRICS = ("mae", "ssim", "ssim3d", "grad_err_total", "grad_s1_err_total")
DEPLOYABLE = "DEPLOYABLE"
MECHANISM = "ORACLE_MECHANISM"
OOD = "CONTRADICTORY_OR_OOD"


def value(unit, region, metric, *, view="raw", reference="V0"):
    """One metric of a unit; None when the unit failed or the row/metric is NA."""
    if not unit or unit.get("status") != "COMPLETE":
        return None
    for row in unit["rows"]:
        if row.get("view") == view and row.get("reference") == reference and row.get("region") == region:
            result = row.get(metric)
            return None if result is None or (isinstance(result, float) and not math.isfinite(result)) else result
    return None


# ----------------------------------------------------------------------------------------------- floors ----

def floor_table(first, second, multiplier=5.0, metrics=FLOOR_METRICS):
    """``numeric_floor = multiplier x |repeat1 - repeat2|`` for every (view, reference, region, metric).

    Two replays of the same arm, inputs, seed and dtype. NA (None) when either replay lacks the value.
    """
    table = {}
    if not first or not second or first.get("status") != "COMPLETE" or second.get("status") != "COMPLETE":
        return table
    index = {(row["view"], row["reference"], row["region"]): row for row in second["rows"]}
    for row in first["rows"]:
        key = (row["view"], row["reference"], row["region"])
        other = index.get(key)
        for metric in metrics:
            a, b = row.get(metric), (other or {}).get(metric)
            table[key + (metric,)] = (None if a is None or b is None else multiplier * abs(float(a) - float(b)))
    return table


def floor_rows(floors):
    """Flat rows of ``{(case, init): table}`` for the CSV."""
    rows = []
    for (case, init), table in sorted(floors.items()):
        for (view, reference, region, metric), floor in sorted(table.items()):
            rows.append({"case": case, "init": init, "view": view, "reference": reference, "region": region,
                         "metric": metric, "numeric_floor": floor,
                         "rule": "5 x |replay1 - replay2|, same inputs/seed/dtype; numerical, not seed variation"})
    return rows


# ---------------------------------------------------------------------------------------------- effects ----

def _relative(new, old, minimum):
    if new is None or old is None or old <= minimum:
        return None
    return (new - old) / old


def effect(candidate, reference, floors, effects, *, primary="C", guard="G_O", screen_only=True,
           tolerances=None):
    """Effect label of candidate vs reference on one pilot (raw vs V0), with guards (card §6.4)."""
    tolerances = tolerances or {}
    minimum = float(tolerances.get("baseline_mae_min", 1e-8))
    preserve = float(tolerances.get("preserve_max_abs", 1e-6))
    get = lambda unit, region, metric: value(unit, region, metric)
    row = {"primary_region": primary, "guard_region": guard,
           "candidate_mae": get(candidate, primary, "mae"), "reference_mae": get(reference, primary, "mae"),
           "candidate_ssim3d": get(candidate, primary, "ssim3d"), "reference_ssim3d": get(reference, primary, "ssim3d"),
           "floor_mae": floors.get(("raw", "V0", primary, "mae")),
           "floor_ssim3d": floors.get(("raw", "V0", primary, "ssim3d"))}
    if any(row[key] is None for key in ("candidate_mae", "reference_mae", "candidate_ssim3d", "reference_ssim3d")):
        return dict(row, label="NA_PRIMARY", direction=None)
    d_mae = row["candidate_mae"] - row["reference_mae"]
    d_ssim = row["candidate_ssim3d"] - row["reference_ssim3d"]
    relative = _relative(row["candidate_mae"], row["reference_mae"], minimum)
    row.update(delta_mae=d_mae, delta_ssim3d=d_ssim, relative_mae=relative,
               relative_mae_na_reason="" if relative is not None else f"baseline_mae_le_{minimum:g}")
    if row["floor_mae"] is None or row["floor_ssim3d"] is None:
        return dict(row, label="FLOOR_NA", direction=None)
    beyond_mae, beyond_ssim = abs(d_mae) > row["floor_mae"], abs(d_ssim) > row["floor_ssim3d"]
    row.update(mae_beyond_floor=beyond_mae, ssim3d_beyond_floor=beyond_ssim,
               mae_status="" if beyond_mae else "NUMERICALLY_UNRESOLVED",
               ssim3d_status="" if beyond_ssim else "NUMERICALLY_UNRESOLVED")
    # guards (each NA -> unassessed, never a pass)
    g_rel = _relative(get(candidate, guard, "mae"), get(reference, guard, "mae"), minimum)
    e_rel = _relative(get(candidate, primary, "grad_err_total"), get(reference, primary, "grad_err_total"), minimum)
    keep = [unit.get("preserve_max") for unit in (candidate, reference)]
    limit = float(effects["guard_relative_increase"])
    guards = {"guard_G_mae_relative": g_rel, "guard_C_gradient_relative": e_rel,
              "guard_outside_F_max_abs": max(keep) if all(v is not None for v in keep) else None}
    passed = {"guard_G_mae": None if g_rel is None else g_rel <= limit,
              "guard_C_gradient": None if e_rel is None else e_rel <= limit,
              "guard_outside_F": None if guards["guard_outside_F_max_abs"] is None
              else guards["guard_outside_F_max_abs"] <= preserve}
    row.update(guards, **passed)
    direction = ("improves" if d_mae < 0 and d_ssim > 0 else "worsens" if d_mae > 0 and d_ssim < 0 else "mixed")
    row["direction"] = direction
    edge_worse = e_rel is not None and e_rel > limit
    if not beyond_mae and not beyond_ssim:
        label = "NO_DETECTED_EFFECT_IN_THIS_TEST"
    elif beyond_mae and d_mae < 0 and ((beyond_ssim and d_ssim < 0) or edge_worse):
        label = "SMOOTHING_OR_TRADEOFF"
    elif (relative is not None and relative <= -float(effects["mae_relative_reduction"])
          and d_ssim >= float(effects["ssim3d_gain"]) and beyond_mae and beyond_ssim and d_mae < 0):
        if any(flag is False for flag in passed.values()):
            label = "GUARD_FAILED"
        elif any(flag is None for flag in passed.values()):
            label = "MATERIAL_RESCUE_GUARD_UNASSESSED"
        else:
            label = "MATERIAL_RESCUE"
        if screen_only and label.startswith("MATERIAL_RESCUE"):
            label += "_SCREEN_ONLY"
    else:
        label = "DETECTABLE_NOT_SUFFICIENT"
    return dict(row, label=label)


def rescued(row):
    """A rescue whose guards all passed (screen-only suffix allowed)."""
    return row.get("label") in ("MATERIAL_RESCUE", "MATERIAL_RESCUE_SCREEN_ONLY")


def pilot_label(rows):
    """Both pilots rescued -> SCREEN_SIGNAL; one, or opposite directions -> MIXED_SIGNAL; else per-pilot labels."""
    labels = [row.get("label") for row in rows]
    if len(rows) >= 2 and all(rescued(row) for row in rows):
        return "SCREEN_SIGNAL"
    directions = {row.get("direction") for row in rows if row.get("direction") in ("improves", "worsens")}
    if any(rescued(row) for row in rows) or len(directions) > 1:
        return "MIXED_SIGNAL"
    if len(set(labels)) == 1:
        return labels[0]
    return "NO_SCREEN_SIGNAL:" + "/".join(str(label) for label in labels)


# --------------------------------------------------------------------------------------- candidate freeze ----

def comparison(cid, kind, pilots, *, changes=1, runtime_s=None, candidate_arm=None, reference_arm=None,
               note=""):
    """A candidate/reference pair with per-pilot effects (``pilots``: {alias: effect row})."""
    rows = list(pilots.values())
    rel = [row.get("relative_mae") for row in rows if row.get("relative_mae") is not None]
    return {"id": cid, "kind": kind, "changes": changes, "runtime_s": runtime_s, "candidate_arm": candidate_arm,
            "reference_arm": reference_arm, "pilots": pilots, "pilot_label": pilot_label(rows),
            "median_relative_mae": float(np.median(rel)) if len(rel) == len(rows) and rows else None,
            "median_delta_mae": (float(np.median([row["delta_mae"] for row in rows]))
                                 if rows and all(row.get("delta_mae") is not None for row in rows) else None),
            "floor_mae_median": (float(np.median([row["floor_mae"] for row in rows]))
                                 if rows and all(row.get("floor_mae") is not None for row in rows) else None),
            "note": note}


def freeze(comparisons, *, fill_guards=None):
    """Pick at most one deployable candidate from seed 11 (card §12.1); otherwise an oracle mechanism pair.

    Order: largest median oracle-C MAE reduction; candidates whose medians differ by less than the
    numeric floor are tied and ordered by fewer changes, lower runtime, then ID. ``fill_guards`` maps a
    comparison id to False when its PRE-fill track failed a guard (excluded, not reordered).
    """
    fill_guards = fill_guards or {}
    qualified = [c for c in comparisons if c["kind"] == DEPLOYABLE and c["pilot_label"] == "SCREEN_SIGNAL"
                 and fill_guards.get(c["id"], True) is not False]
    record = {"rule": "deployable SCREEN_SIGNAL on oracle C at seed 11; ties within the numeric floor -> "
                      "fewer changes, lower runtime, arm ID", "qualified": [c["id"] for c in qualified],
              "considered": [{"id": c["id"], "kind": c["kind"], "pilot_label": c["pilot_label"],
                              "median_relative_mae": c["median_relative_mae"]} for c in comparisons]}
    if qualified:
        qualified.sort(key=lambda c: (c["median_relative_mae"], c["id"]))
        best = qualified[0]
        tied = [c for c in qualified
                if abs(c["median_delta_mae"] - best["median_delta_mae"]) < (best["floor_mae_median"] or 0.0)]
        tied = tied or [best]
        tied.sort(key=lambda c: (c["changes"], c["runtime_s"] if c["runtime_s"] is not None else math.inf, c["id"]))
        chosen = tied[0]
        return dict(record, status="CANDIDATE", candidate=chosen["id"], candidate_arm=chosen["candidate_arm"],
                    reference_arm=chosen["reference_arm"], kind=DEPLOYABLE, tied=[c["id"] for c in tied])
    mechanism = [c for c in comparisons if c["kind"] == MECHANISM and c["pilot_label"] == "SCREEN_SIGNAL"]
    if mechanism:
        chosen = min(mechanism, key=lambda c: (c["median_delta_mae"], c["id"]))
        return dict(record, status="MECHANISM_ONLY", candidate=chosen["id"], candidate_arm=chosen["candidate_arm"],
                    reference_arm=chosen["reference_arm"], kind=MECHANISM,
                    reading="only an oracle POST-informed arm rescued: no deployable candidate; context-matched "
                            "training/inpainting is the direction, not POST at inference")
    return dict(record, status="NONE", candidate=None, candidate_arm=None, reference_arm=None, kind=None)


# ------------------------------------------------------------------------------------------- seed check ----

def seed_check(per_seed, effects):
    """``per_seed``: {alias: {seed: effect row}} for the frozen pair (card §12.1).

    SEED_STABLE_SCREEN: per pilot, mean relative MAE and mean SSIM3D gain meet the practical
    thresholds, >= 2/3 seeds improve beyond the floor in both MAE and SSIM3D, no seed worsens beyond
    the floor in either, and every guard passes on every seed. A reversal beyond the floor ->
    SEED_SENSITIVE; a missing guard or primary -> UNASSESSED.
    """
    pilots, labels = {}, []
    for alias, seeds in sorted(per_seed.items()):
        rows = [seeds[s] for s in sorted(seeds)]
        rel = [row.get("relative_mae") for row in rows]
        gain = [row.get("delta_ssim3d") for row in rows]
        entry = {"seeds": sorted(seeds), "relative_mae": rel, "delta_ssim3d": gain,
                 "delta_mae": [row.get("delta_mae") for row in rows]}
        if any(v is None for v in rel + gain) or any(row.get("label") in ("NA_PRIMARY", "FLOOR_NA") for row in rows):
            entry["label"] = "UNASSESSED"
        else:
            improve = [bool(row["mae_beyond_floor"] and row["ssim3d_beyond_floor"] and row["delta_mae"] < 0
                            and row["delta_ssim3d"] > 0) for row in rows]
            worse = [bool((row["mae_beyond_floor"] and row["delta_mae"] > 0)
                          or (row["ssim3d_beyond_floor"] and row["delta_ssim3d"] < 0)) for row in rows]
            guards = [[row.get(key) for key in ("guard_G_mae", "guard_C_gradient", "guard_outside_F")] for row in rows]
            mean_ok = (np.mean(rel) <= -float(effects["mae_relative_reduction"])
                       and np.mean(gain) >= float(effects["ssim3d_gain"]))
            entry.update(mean_relative_mae=float(np.mean(rel)), mean_delta_ssim3d=float(np.mean(gain)),
                         range_relative_mae=[float(min(rel)), float(max(rel))],
                         range_delta_ssim3d=[float(min(gain)), float(max(gain))],
                         seeds_improving_beyond_floor=int(sum(improve)), seeds_worse_beyond_floor=int(sum(worse)),
                         sign_agreement=f"{int(sum(improve))}/{len(rows)}")
            if any(worse) and any(improve):
                entry["label"] = "SEED_SENSITIVE"
            elif any(g is None for gs in guards for g in gs):
                entry["label"] = "UNASSESSED"
            elif mean_ok and sum(improve) >= 2 and not any(worse) and all(g for gs in guards for g in gs):
                entry["label"] = "SEED_STABLE_SCREEN"
            else:
                entry["label"] = "NOT_SEED_STABLE"
        pilots[alias] = entry
        labels.append(entry["label"])
    if labels and all(label == "SEED_STABLE_SCREEN" for label in labels):
        overall = "SEED_STABLE_SCREEN"
    elif "SEED_SENSITIVE" in labels:
        overall = "SEED_SENSITIVE"
    elif "UNASSESSED" in labels:
        overall = "UNASSESSED"
    else:
        overall = "NOT_SEED_STABLE"
    return {"pilots": pilots, "label": overall,
            "reading": "three sampling seeds of the same weights; not three training runs or three patients"}


def bridge(oracle_track, deployed_track):
    """PRE-only bridge (card §12.1): benefit only under TRAIN_OBSERVED -> ORACLE_CONDITION_DEPENDENCE.

    Both maps are ``{alias: effect row}`` of the FILL track: TRAIN_OBSERVED (P2/P3) and DEPLOYED_ZERO.
    """
    def improves(row):
        return bool(row and row.get("mae_beyond_floor") and row.get("ssim3d_beyond_floor")
                    and row.get("delta_mae", 0) < 0 and row.get("delta_ssim3d", 0) > 0)

    pilots = {}
    for alias in sorted(set(oracle_track) | set(deployed_track)):
        a, b = oracle_track.get(alias), deployed_track.get(alias)
        guard = None if not b else b.get("guard_outside_F")
        if not b or b.get("label") in ("NA_PRIMARY", "FLOOR_NA"):
            label = "NA"
        elif improves(a) and not improves(b):
            label = "ORACLE_CONDITION_DEPENDENCE"
        elif improves(b):
            label = "BRIDGE_CONSISTENT_DESCRIPTIVE"
        else:
            label = "NO_FILL_EFFECT_EITHER_TRACK"
        pilots[alias] = {"label": label, "train_observed": a and a.get("label"), "deployed_zero": b and b.get("label"),
                         "guard_outside_F": guard}
    labels = {row["label"] for row in pilots.values()}
    overall = ("ORACLE_CONDITION_DEPENDENCE" if "ORACLE_CONDITION_DEPENDENCE" in labels
               else "BRIDGE_CONSISTENT_DESCRIPTIVE" if labels == {"BRIDGE_CONSISTENT_DESCRIPTIVE"}
               else "NA" if labels == {"NA"} else "NO_PRE_ONLY_BENEFIT_SHOWN")
    return {"pilots": pilots, "label": overall,
            "reading": "POST references are descriptive in the PRE-only track; no realism or outcome claim"}


# ------------------------------------------------------------------------------------------ replication ----

def bootstrap(values, *, resamples, seed, statistic=np.mean):
    """Patient bootstrap percentile 95% CI (descriptive with n <= 6)."""
    values = np.asarray([v for v in values if v is not None], float)
    if values.size < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(int(resamples), values.size))
    stats = np.apply_along_axis(statistic, 1, values[draws])
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def loo_range(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    means = [float(np.mean(values[:i] + values[i + 1:])) for i in range(len(values))]
    return [min(means), max(means)]


def replication(patients, effects, *, resamples, seed, planned, minimum_cases=4, tolerances=None):
    """Patient-level replication (card §12.2); ``patients``: {alias: {seed: (candidate unit, reference unit)}}.

    Seeds are averaged within a patient first; paired effects are per patient; failures stay in the
    planned denominator.
    """
    tolerances = tolerances or {}
    minimum = float(tolerances.get("baseline_mae_min", 1e-8))
    preserve = float(tolerances.get("preserve_max_abs", 1e-6))
    limit = float(effects["guard_relative_increase"])
    table, rel, gain = [], [], []
    attempted = complete = failed = 0
    for alias, seeds in sorted(patients.items()):
        values = {key: [] for key in ("cm", "rm", "cs", "rs", "cg", "rg", "ce", "re")}
        preserve_ok, outputs = [], 0
        for s, (cand, ref) in sorted(seeds.items()):
            for unit in (cand, ref):
                attempted += 1
                if unit and unit.get("status") == "COMPLETE":
                    complete += 1
                    preserve_ok.append(unit.get("preserve_max") is not None and unit["preserve_max"] <= preserve)
                    outputs += 1
                else:
                    failed += 1
            for key, unit, region, metric in (("cm", cand, "C", "mae"), ("rm", ref, "C", "mae"),
                                              ("cs", cand, "C", "ssim3d"), ("rs", ref, "C", "ssim3d"),
                                              ("cg", cand, "G_O", "mae"), ("rg", ref, "G_O", "mae"),
                                              ("ce", cand, "C", "grad_err_total"), ("re", ref, "C", "grad_err_total")):
                values[key].append(value(unit, region, metric))
        mean = {key: (float(np.mean(v)) if v and all(x is not None for x in v) else None) for key, v in values.items()}
        r = _relative(mean["cm"], mean["rm"], minimum)
        s_gain = None if mean["cs"] is None or mean["rs"] is None else mean["cs"] - mean["rs"]
        g = _relative(mean["cg"], mean["rg"], minimum)
        e = _relative(mean["ce"], mean["re"], minimum)
        guards = {"G_mae": None if g is None else g <= limit, "C_gradient": None if e is None else e <= limit,
                  "outside_F_every_output": (all(preserve_ok) and outputs == 2 * len(seeds)) if seeds else None}
        both = None if r is None or s_gain is None else (r < 0 and s_gain > 0)
        table.append({"case": alias, "seeds": sorted(seeds), "candidate_mae": mean["cm"], "reference_mae": mean["rm"],
                      "relative_mae": r, "candidate_ssim3d": mean["cs"], "reference_ssim3d": mean["rs"],
                      "delta_ssim3d": s_gain, "G_O_mae_relative": g, "C_gradient_relative": e,
                      **{f"guard_{k}": v for k, v in guards.items()}, "both_endpoints_improve": both})
        rel.append(r)
        gain.append(s_gain)
    usable = [row for row in table if row["relative_mae"] is not None and row["delta_ssim3d"] is not None]
    n = len(usable)
    summary = {"planned_outputs": planned, "attempted": attempted, "complete": complete, "failed": failed,
               "patients": len(table), "patients_with_primary": n}
    if n < minimum_cases:
        return {"table": table, "summary": dict(summary, label="INSUFFICIENT_CASES")}
    rel_u = [row["relative_mae"] for row in usable]
    gain_u = [row["delta_ssim3d"] for row in usable]
    same = sum(bool(row["both_endpoints_improve"]) for row in usable)
    guards_ok = all(row["guard_G_mae"] is True and row["guard_C_gradient"] is True
                    and row["guard_outside_F_every_output"] is True for row in usable)
    needed = n if n < 6 else 5
    meets = (float(np.median(rel_u)) <= -float(effects["mae_relative_reduction"])
             and float(np.median(gain_u)) >= float(effects["ssim3d_gain"]) and same >= needed and guards_ok
             and n == len(table))
    ci_rel = bootstrap(rel_u, resamples=resamples, seed=seed)
    ci_gain = bootstrap(gain_u, resamples=resamples, seed=seed)
    label = "REPLICATED_TRAIN_SIGNAL" if meets else "NOT_REPLICATED"
    if meets and n < 6:
        label += "_LIMITED"
    crosses = (ci_rel is not None and ci_rel[0] <= 0 <= ci_rel[1]) or (ci_gain is not None and ci_gain[0] <= 0 <= ci_gain[1])
    summary.update(label=label, median_relative_mae=float(np.median(rel_u)), median_delta_ssim3d=float(np.median(gain_u)),
                   min_relative_mae=float(min(rel_u)), max_relative_mae=float(max(rel_u)),
                   min_delta_ssim3d=float(min(gain_u)), max_delta_ssim3d=float(max(gain_u)),
                   cases_both_improve=f"{same}/{n}", guards_all_patients=guards_ok,
                   bootstrap_ci95_mean_relative_mae=ci_rel, bootstrap_ci95_mean_delta_ssim3d=ci_gain,
                   loo_range_mean_relative_mae=loo_range(rel_u), loo_range_mean_delta_ssim3d=loo_range(gain_u),
                   ci_crosses_zero=crosses,
                   reading=("consistent exploratory signal, not robust benefit" if meets and crosses else
                            "descriptive patient-level CI with n <= 6; no unseen-patient generalization claim"))
    return {"table": table, "summary": summary}


# ---------------------------------------------------------------------------------------- cause ledger ----

LEDGER = {
    "H0": "Implementation error (scheduler, timestep, latent scale, checkpoint, CFG, channels, decode)",
    "H1": "Outside context and PRE anchoring corrupt the inside prediction",
    "H2": "Fill initializer lacks morphology, or the noise level/trajectory is unsuitable",
    "H3": "PRE/mask/SDF/text conditions unused or misused",
    "H4": "F too wide, regenerating tissue needlessly",
    "H5": "Whole-crop loss/timesteps and exposure hide the ROI error",
    "H6": "Insufficient adaptation after the image-only conversion / warm start",
    "H7": "CFG, AR noise or z-TV aggravate the error",
    "H8": "Data/registration error or heterogeneity makes supervision hard",
}


def ledger_row(hid, status, evidence, missing="", cost=""):
    return {"hypothesis": hid, "statement": LEDGER[hid], "status": status, "evidence": evidence,
            "missing_test": missing, "cost": cost}


def cause_ledger(results):
    """Draft H0-H8 ledger from run results (labels only; the researcher writes the final reading).

    ``results`` keys (any may be missing): ``p0_pass``, ``comparisons`` {id: comparison},
    ``p1_context`` (outside-context one-step label), ``p4`` {"A", "B", "C", "D"} statuses/labels.
    """
    comps = results.get("comparisons", {})
    label = lambda cid: (comps.get(cid) or {}).get("pilot_label", "NOT_RUN")

    def status(cids):
        labels = [label(cid) for cid in cids]
        if any(item == "SCREEN_SIGNAL" for item in labels):
            return "SUPPORTED_SCREEN"
        if all(item == "NOT_RUN" for item in labels):
            return "NOT_RUN_NOT_RESOLVED"
        if any(item.startswith(("MIXED", "DETECTABLE", "NO_SCREEN")) for item in labels):
            return "UNRESOLVED"
        return "WEAKENED_IN_THIS_TEST"

    p4 = results.get("p4", {})
    rows = [
        ledger_row("H0", "NO_DEFECT_DETECTED" if results.get("p0_pass") else
                   ("DEFECT_OR_UNVERIFIED" if results.get("p0_pass") is False else "NOT_RUN_NOT_RESOLVED"),
                   "P0 identity, analytic/parity fixtures and model checks",
                   "" if results.get("p0_pass") else "P0 model checks on the GPU"),
        ledger_row("H1", status(["B-OO_vs_B-OP", "B-FO_vs_B-FP", "B-OR_vs_B-OP", "B-FR_vs_B-FP"]),
                   f"P2 anchors: {label('B-OO_vs_B-OP')}; P1 outside context: {results.get('p1_context', 'NOT_RUN')}",
                   "P2 anchor arms"),
        ledger_row("H2", status(["B-OP_vs_B-FP", "P3-T101_vs_B", "P3-T301_vs_B", "P3-S100_vs_B"]),
                   f"oracle vs fill: {label('B-OP_vs_B-FP')}; t/schedule probes", "P2/P3-T/P3-S"),
        ledger_row("H3", "DESCRIPTIVE_ONE_STEP" if results.get("p1_conditions") else "NOT_RUN_NOT_RESOLVED",
                   f"P1 condition interventions: {results.get('p1_conditions', 'NOT_RUN')}; P3-C full trajectories",
                   "P1 C0-C7 and P3-C"),
        ledger_row("H4", status(["P3-F_FILL_small_vs_B-FP", "P3-F_ORACLE_small_vs_wide"]),
                   f"F_small: {label('P3-F_ORACLE_small_vs_wide')}", "P3-F"),
        ledger_row("H5", "NOT_RUN_NOT_RESOLVED" if not p4.get("C") else status(["T1_vs_T0", "T2_vs_T0", "T3_vs_T0"]),
                   f"P4-A audit: {p4.get('A', 'NOT_RUN')}; T1/T2/T3 vs T0", "P4-A and P4-C arms"),
        ledger_row("H6", "NOT_RUN_NOT_RESOLVED" if not p4.get("B") and not p4.get("C") else status(["T0_vs_parent"]),
                   f"P4-B: {p4.get('B', 'NOT_RUN')}; T0 vs parent: {label('T0_vs_parent')}",
                   "P4-B fixed fit and P4-C T0"),
        ledger_row("H7", status(["P3-CFG_vs_B", "P3-N_vs_B", "P3-TV_vs_B"]),
                   f"CFG {label('P3-CFG_vs_B')}, rho0 {label('P3-N_vs_B')}, TV {label('P3-TV_vs_B')}", "P3-CFG/N/TV"),
        ledger_row("H8", "UNRESOLVED", "same-POST restoration vs paired PRE->POST only; no cavity GT or landmarks",
                   "cavity GT / landmark audit (outside this card)"),
    ]
    return rows


DECISIONS = (
    ("technical", "Analytic/parity/identity fail", "Fix the defect, one regression replay; no architecture change"),
    ("context", "POST outside context rescues oracle, PRE context does not",
     "Context-matched training/inpainting; never POST at deployment"),
    ("release", "RELEASE rescues core but breaks raw anatomy outside F", "Learn transition/context; keep composition guard"),
    ("oracle_only", "Oracle good, FILL still gray", "PRE-conditioned inpainting/translation training"),
    ("low_t", "Lower t only keeps the fill, oracle improves", "Lower t is not a fix; learn the transformation"),
    ("t0", "T0 helps on held-out cases; T1/T2/T3 not better than T0", "Consider main training with fixed evaluation"),
    ("t1", "T1 better than T0", "Confirm one ROI-balanced objective"),
    ("t2", "T2 better than T0", "Adjust sampler/coverage, keep the loss"),
    ("t3", "T3 better than T0", "Adjust the timestep recipe"),
    ("u1", "U1 better than matched U0", "Bring noisy-boundary exposure into the conditional recipe"),
    ("fit_only", "Fixed tuple fits; fresh noise/full sampling poor", "Prioritize the learning distribution/task"),
    ("retire", "No fit and no rescue although technically correct", "Retire this I12 recipe within the tested budget"),
)


MECHANISM_ROWS = (("B-OO", "context"), ("B-FO", "context"), ("B-OR", "release"), ("B-FR", "release"),
                  ("P3-T", "low_t"), ("B-OP_vs_B-FP", "oracle_only"))
CANDIDATE_ROWS = {"T0_vs_parent": "t0", "T1_vs_T0": "t1", "T2_vs_T0": "t2", "T3_vs_T0": "t3", "U1_vs_U0": "u1"}


def decision_draft(ledger, freeze_record, seed_record, bridge_record, replication_record, p4):
    """DRAFT memo inputs: matched §13 rows and the evidence; the researcher writes the decision.

    A row is matched on the labels it names only (seed 11 freeze, P4-B fit, P0): "retire" needs a
    passed P0, a run P4-B without fit and no rescued pair; an unrun P4-B never counts as "no fit".
    """
    matched = []
    frozen, p4 = freeze_record or {}, p4 or {}
    status, candidate = frozen.get("status"), str(frozen.get("candidate"))
    if any(row["hypothesis"] == "H0" and row["status"] == "DEFECT_OR_UNVERIFIED" for row in ledger):
        matched.append("technical")
    if status == "MECHANISM_ONLY":
        matched += [key for prefix, key in MECHANISM_ROWS if candidate.startswith(prefix)][:1]
    if status == "CANDIDATE" and candidate in CANDIDATE_ROWS:
        matched.append(CANDIDATE_ROWS[candidate])
    if p4.get("B") == "FIT_SIGNAL" and status != "CANDIDATE":
        matched.append("fit_only")
    technical_ok = any(row["hypothesis"] == "H0" and row["status"] == "NO_DEFECT_DETECTED" for row in ledger)
    if technical_ok and status == "NONE" and p4.get("B") == "BOUNDED_FIT_FAILURE":
        matched.append("retire")
    final = ("RETIRE_CURRENT_RECIPE_WITHIN_TESTED_BUDGET" if "retire" in matched and
             (replication_record or {}).get("summary", {}).get("label") != "REPLICATED_TRAIN_SIGNAL"
             else "INCONCLUSIVE_WITH_DECISION")
    return {"status": "DRAFT_FOR_RESEARCHER_REVIEW", "matched_decision_rows": [
        {"key": key, "result": result, "next": action} for key, result, action in DECISIONS if key in matched],
        "freeze": freeze_record, "seed_check": seed_record, "bridge": bridge_record,
        "replication": (replication_record or {}).get("summary"), "final_label_draft": final,
        "not_claimed": ["clinical promotion", "synthetic utility", "unseen-patient generalization",
                        "PRE-only realism from POST-reference fidelity"]}
