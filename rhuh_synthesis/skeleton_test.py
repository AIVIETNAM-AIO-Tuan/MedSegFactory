"""EXP-2026-016: the arms, readouts and frozen decision rules of the K1 skeleton test (CPU; no model, no Drive).

Card ``experiments/registry/EXP-2026-016.md``; settings ``configs/experiments/EXP-2026-016.json``. The run itself
(models, Drive, resume, figures) is ``skeleton_test_run``; the masks and regions are ``skeleton_geometry``.

- Images are read in f units, ``f = (I - mu) / (brain - mu)`` with test_r1's ``mu`` and ``brain`` per case. R's
  parity with test_r1 is in raw I and in f.
- A unit is one (arm, case, seed). Its readouts are taken from the saved frame slab read back from disk.
- Per case, paired differences are taken per seed and averaged over the seeds. A case enters a comparison only
  when its regions are defined (``skeleton_geometry``) and every seed of every arm involved is finite.
- Rules are read from top to bottom; the first match wins. Every condition holds within one case. Fewer than
  ``min_cases`` evaluable cases: INCONCLUSIVE. A blocked run or a failed unit: BLOCKED; an arm not finished:
  INCOMPLETE. The quality axis (seam, drift outside U, the researcher's image review) is separate: a positive
  response with a quality flag reads EFFECT_WITH_ARTIFACTS.

These are technical thresholds fixed before the run, not clinical ones. Nothing here names a patient.
"""
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from .cavity_test import ARM_A
from .skeleton_geometry import ARMS, DIRECTIONS, NOISE_ARMS

CONFIG = "configs/experiments/EXP-2026-016.json"
VERSION = "k1-skeleton-v1"
PHASES = ("G", "R", "CORE", "SE")
PHASE_ARMS = {"R": ("R",), "CORE": ("N0", "SK", "SS"), "SE": ("SE",)}
COMPARISON_ARMS = {"adherence": ("N0", "SK"), "location": ("SK", "SS"), "shape": ("SK", "SE")}
POSITIVE = frozenset({"PASS", "FOLLOWS", "APPEARS_ONLY", "LEAVES_ONLY", "APPEARANCE_ONLY"})
REGION_OF = {"R": "K", "N0": "K", "SK": "K", "SS": "own_SS", "SE": "own_SE"}  # each arm's own skeleton, eroded
PLACE_OF = {"R": "E", "N0": "U", "SK": "U", "SS": "U", "SE": "U"}  # the region the arm generates
SAMPLER_KEYS = ("sampler", "image", "t_start", "mask_stream", "mask", "scenario")
TAGS = ("INFERENCE_ONLY", "DEVELOPMENT_CASES", "SYNTHETIC_SCENARIO_MASKS", "NOT_CLINICALLY_VALIDATED")


# ----------------------------------------------------------------------------------------------- config ----

def load_config(repo_root="."):
    """The registered config, validated."""
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    return validate_config(cfg)


def _positive(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def validate_config(cfg):
    """Refuse any arm table, geometry or rule other than the card's."""
    if cfg.get("experiment") != "EXP-2026-016" or cfg.get("version") != VERSION:
        raise ValueError("Not the registered EXP-2026-016 config")
    if tuple(cfg.get("phases") or ()) != PHASES:
        raise ValueError(f"Phases must be {PHASES}, in this order")
    arms = cfg.get("arms") or {}
    if set(arms) != set(ARMS) or len(arms) != len(ARMS):  # a run's config.json is key-sorted: order is ARMS's
        raise ValueError(f"Arms must be exactly {ARMS}")
    r = arms["R"]
    if ({key: r[key] for key in SAMPLER_KEYS} != {key: ARM_A[key] for key in SAMPLER_KEYS}
            or r["region"] != "E" or r["phase"] != "R"):
        raise ValueError("R must be test_r1's arm A (cavity_test.ARM_A) on test_r1's region E")
    for arm in NOISE_ARMS:
        spec = arms[arm]
        wanted = {"sampler": "localized", "image": "copy", "t_start": None, "mask_stream": "fixed", "mask": arm,
                  "scenario": "skeleton", "region": "U"}
        if any(spec.get(key) != value for key, value in wanted.items()):
            raise ValueError(f"{arm}: a noise arm starts from noise in U with its own fixed mask and shared prompts")
        if arm not in PHASE_ARMS[spec["phase"]]:
            raise ValueError(f"{arm} is not an arm of phase {spec['phase']}")
    seeds = cfg.get("seeds") or []
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)):
        raise ValueError("Seeds must be unique integers")
    geometry = cfg["geometry"]
    if list(geometry["shift"]["directions"]) != list(DIRECTIONS):
        raise ValueError(f"Shift directions must be {list(DIRECTIONS)}, in this order")
    numbers = [geometry["erode_mm"], geometry["min_region_voxels"], geometry["u_dilate_mm"], geometry["shift"]["mm"],
               geometry["shift"]["min_kept_fraction"], geometry["ellipse"]["roughness"], geometry["ellipse"]["sigma_mm"],
               geometry["ellipse"]["volume_tolerance"], geometry["ellipse"]["max_iterations"],
               geometry["ellipse"]["max_tau"], geometry["ellipse"]["pca_degenerate_ratio"],
               *cfg["decision"].values(), *cfg["flags"].values(), *cfg["parity"].values(),
               *[v for v in cfg["metrics"].values()]]
    if not all(_positive(v) for v in numbers) or len(geometry["ellipse"]["ratio"]) != 3:
        raise ValueError("Geometry, metric, decision, flag and parity settings must be positive numbers")
    if not cfg["parity"]["flag_f"] < cfg["parity"]["block_f"]:
        raise ValueError("The parity flag must lie below the parity block")
    if cfg["decision"]["min_cases"] < 2:
        raise ValueError("At least 2 cases are needed for k = n - 1")
    if cfg["figures"]["seed"] not in seeds:
        raise ValueError("The figure seed must be one of the seeds")
    return cfg


def sampler_spec(cfg, arm):
    """The arm's spec for ``SlabSampler.run``."""
    return {key: cfg["arms"][arm][key] for key in SAMPLER_KEYS}


def unit_key(arm, label, seed):
    return f"{arm}|{label}|s{int(seed)}"


def planned_units(cfg, labels, case_arms):
    """Every planned unit in run order: R for every case first, then per case the CORE arms, then SE.

    ``case_arms`` is ``{label: geometry record["arms"]}``; a case without noise arms (geometry NA) only has R.
    """
    seeds, out = cfg["seeds"], []
    for phase in ("R", "CORE", "SE"):
        for label in labels:
            arms = ("R",) if phase == "R" else [a for a in PHASE_ARMS[phase] if a in case_arms.get(label, ())]
            for arm in arms:
                out.extend({"key": unit_key(arm, label, s), "arm": arm, "case": label, "seed": int(s), "phase": phase}
                           for s in seeds)
    return out


def plan_summary(repo_root="."):
    """What the run will do, from the configs alone (no data, model, GPU or Drive): CLI ``--check``."""
    cfg = load_config(repo_root)
    exp001 = json.loads((Path(repo_root) / cfg["frozen_configs"]["EXP-2026-001"]).read_text(encoding="utf-8"))
    d2 = json.loads((Path(repo_root) / cfg["frozen_configs"]["EXP-2026-008_d2"]).read_text(encoding="utf-8"))
    steps = exp001["sampling"]["num_inference_steps"]
    timesteps = ddim_timesteps(steps)
    start = d2["starts"][cfg["arms"]["R"]["t_start"]]
    r_steps = len([t for t in timesteps if t <= start])
    if r_steps != cfg["arms"]["R"]["steps"] or steps != cfg["arms"]["SK"]["steps"]:
        raise ValueError(f"Registered steps differ from the schedule: R {r_steps}, noise arms {steps}")
    labels = [f"V{k}" for k in range(1, 8)]
    units = planned_units(cfg, labels, {label: NOISE_ARMS for label in labels})
    return {"experiment": cfg["experiment"], "card": cfg["card"], "arms": list(cfg["arms"]),
            "seeds": cfg["seeds"], "phases": list(PHASES), "planned_units_at_most": len(units),
            "steps": {"R": r_steps, "noise_arms": steps}, "R_timesteps": [t for t in timesteps if t <= start],
            "first_timestep": timesteps[0], "guidance_scale": exp001["sampling"]["guidance_scale"],
            "decision": cfg["decision"], "flags": cfg["flags"], "parity": cfg["parity"], "estimates": cfg["estimates"],
            "output": "/".join(cfg["output"]["drive_base"] + cfg["output"]["drive_run"]) + "/<RUN_TAG>"}


def ddim_timesteps(steps):
    """The timesteps of the frozen DDIM scheduler (``model.reference_ddim_scheduler``): 981, 961, ..., 1 for 50."""
    from .model import reference_ddim_scheduler

    scheduler = reference_ddim_scheduler()
    scheduler.set_timesteps(int(steps))
    return [int(t) for t in scheduler.timesteps]


# ------------------------------------------------------------------------------------------- readouts ----

def f_scale(image, level):
    """``(I - mu) / (brain - mu)``, float32."""
    scale = float(level["brain"]) - float(level["mu"])
    return (np.asarray(image, np.float32) - np.float32(level["mu"])) / np.float32(scale)


def _values(image, region):
    values = np.asarray(image)[np.asarray(region, bool)]
    if values.size and not np.isfinite(values).all():
        raise FloatingPointError("A non-finite value inside a valid region")
    return values


def region_median(image, region, floor):
    """Median over the region; None below ``floor`` voxels."""
    values = _values(image, region)
    return None if values.size < floor else float(np.median(values))


def dice(a, b):
    """Dice of two masks; None when both are empty."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int((a & b).sum()) / total


def pearson(x, y, floor):
    """Pearson correlation; None under ``floor`` values or when either side is constant."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size < floor or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def gradient_magnitude(image, spacing):
    """In-plane gradient magnitude by central differences over the physical spacing ``(z, y, x)``; NaN at borders."""
    image = np.asarray(image, np.float32)
    gy = np.full(image.shape, np.nan, np.float32)
    gx = np.full(image.shape, np.nan, np.float32)
    gy[:, 1:-1, :] = (image[:, 2:, :] - image[:, :-2, :]) / np.float32(2.0 * spacing[1])
    gx[:, :, 1:-1] = (image[:, :, 2:] - image[:, :, :-2]) / np.float32(2.0 * spacing[2])
    return np.sqrt(gy * gy + gx * gx)


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def unit_metrics(image, masks, level, arm, cfg, *, spacing, round_trip=None):
    """The readouts of one frame slab (a generated unit, or a CPU baseline without ``round_trip``), f units.

    ``masks`` are the case's phase-G slab arrays. ``round_trip`` (the decoded pre-op source, raw) enables the
    descriptive readouts: reconstructed tissue, bright signal, drift outside U and the seam.
    """
    metrics, floor = cfg["metrics"], cfg["geometry"]["min_region_voxels"]
    f = f_scale(image, level)
    valid = np.asarray(masks["valid"], bool)
    out = {"medians": {}, "voxels": {}, "dice": {}}
    for name in ("K", "P_S", "Q_S", "P_E", "Q_E"):
        key = f"region_{name}"
        region = masks.get(key)
        out["medians"][name] = None if region is None else region_median(f, region, floor)
        out["voxels"][name] = 0 if region is None else int(np.asarray(region, bool).sum())
    own = masks.get(f"region_{REGION_OF[arm]}")
    out["medians"]["own"] = None if own is None else region_median(f, own, floor)
    core = _values(np.asarray(image, np.float32), np.asarray(masks["skeleton_SK"], bool) & valid)
    out["core_median_raw"] = float(np.median(core)) if core.size else None  # test_r1's readout (cavity_test)
    place = masks.get(f"footprint_{PLACE_OF[arm]}")
    if place is not None:
        dark = (f < np.float32(metrics["dark_f"])) & np.asarray(place, bool) & valid
        out["dark_voxels"] = int(dark.sum())
        for name in ("SK", "SS", "SE"):
            skeleton = masks.get(f"skeleton_{name}")
            out["dice"][name] = None if skeleton is None else dice(dark, np.asarray(skeleton, bool) & valid)
    if round_trip is None or place is None:
        return out
    g = f_scale(round_trip, level)
    tissue = masks.get(f"tissue_{arm}")
    if tissue is not None:
        x, y = _values(f, tissue), _values(g, tissue)
        out["tissue"] = {"voxels": int(x.size), "mae": float(np.abs(x - y).mean()) if x.size else None,
                         "pearson": pearson(x, y, metrics["pearson_min_voxels"])}
    inside = np.asarray(place, bool) & valid
    x, y = _values(f, inside), _values(g, inside)
    out["bright"] = {"voxels": int(x.size), "fraction": float((x > metrics["bright_f"]).mean()) if x.size else None,
                     "reference_fraction": float((y > metrics["bright_f"]).mean()) if y.size else None}
    far = masks.get(f"far_{PLACE_OF[arm]}")
    x, y = _values(f, far), _values(g, far)
    out["drift"] = {"voxels": int(x.size), "mean_abs": float(np.abs(x - y).mean()) if x.size else None}
    shell = np.asarray(masks[f"shell_{PLACE_OF[arm]}"], bool)
    generated = _values(gradient_magnitude(f, spacing), shell)
    reference = _values(gradient_magnitude(g, spacing), shell)
    gen_mean = float(generated.mean()) if generated.size else None
    ref_mean = float(reference.mean()) if reference.size else None
    ratio = None if gen_mean is None or ref_mean is None or ref_mean < metrics["seam_floor"] else gen_mean / ref_mean
    out["seam"] = {"voxels": int(generated.size), "generated": gen_mean, "reference": ref_mean, "ratio": ratio}
    return out


def seed_diversity(images, region, level, floor):
    """Mean over seed pairs of the mean |f_s - f_s'| over ``region``; None under ``floor`` voxels or < 2 seeds."""
    region = np.asarray(region, bool)
    if region.sum() < floor or len(images) < 2:
        return None
    values = [f_scale(image, level)[region] for image in images]
    pairs = [float(np.abs(values[i] - values[j]).mean()) for i in range(len(values)) for j in range(i + 1, len(values))]
    return float(np.mean(pairs))


# ----------------------------------------------------------------------------------------- comparisons ----

def _per_seed(units, arm, region, seeds):
    values = []
    for seed in seeds:
        value = (units.get(arm, {}).get(seed) or {}).get("medians", {}).get(region)
        if value is None or not math.isfinite(value):
            return None
        values.append(float(value))
    return values


def _paired(units, minuend, subtrahend, region, seeds):
    a, b = _per_seed(units, minuend, region, seeds), _per_seed(units, subtrahend, region, seeds)
    if a is None or b is None:
        return None
    return float(np.mean([x - y for x, y in zip(a, b)]))


def case_comparisons(units, seeds):
    """Per-case readouts from ``{arm: {seed: unit metrics}}``: A, L, a_P, a_Q, a_PE, a_QE and N0's core level.

    A value is None when a region is NA or a seed of an involved arm is missing or not finite.
    """
    level = _per_seed(units, "SK", "K", seeds)
    n0 = _per_seed(units, "N0", "K", seeds)
    return {"A": _paired(units, "N0", "SK", "K", seeds),
            "L": None if level is None else float(np.mean(level)),
            "a_P": _paired(units, "SK", "SS", "P_S", seeds),
            "a_Q": _paired(units, "SS", "SK", "Q_S", seeds),
            "a_PE": _paired(units, "SK", "SE", "P_E", seeds),
            "a_QE": _paired(units, "SE", "SK", "Q_E", seeds),
            "N0_K": None if n0 is None else float(np.mean(n0))}


# --------------------------------------------------------------------------------------------- decisions ----

def adherence_label(rows, delta, level_max, min_cases):
    """BÁM from ``[(A, L)]`` of the evaluable cases: PASS, FAIL or INCONCLUSIVE, with the counts."""
    n = len(rows)
    joint = sum(1 for a, level in rows if a >= delta and level <= level_max)
    darker = sum(1 for a, _ in rows if a >= delta)
    counts = {"n": n, "k": n - 1, "joint": joint, "A_at_least_delta": darker}
    if n < min_cases:
        return "INCONCLUSIVE", dict(counts, reason=f"{n} evaluable case(s) < {min_cases}")
    if joint >= n - 1:
        return "PASS", counts
    if darker <= n / 2:
        return "FAIL", counts
    return "INCONCLUSIVE", counts


def follow_label(rows, delta, min_cases):
    """VỊ TRÍ (or HÌNH with both regions) from ``[(a_P, a_Q)]``: FOLLOWS, APPEARS_ONLY, LEAVES_ONLY, NOT_FOLLOWS or
    INCONCLUSIVE, in this order of precedence."""
    n = len(rows)
    both = sum(1 for p, q in rows if p >= delta and q >= delta)
    appears = sum(1 for p, _ in rows if p >= delta)
    leaves = sum(1 for _, q in rows if q >= delta)
    counts = {"n": n, "k": n - 1, "both": both, "appears": appears, "leaves": leaves}
    if n < min_cases:
        return "INCONCLUSIVE", dict(counts, reason=f"{n} evaluable case(s) < {min_cases}")
    if both >= n - 1:
        return "FOLLOWS", counts
    if appears >= n - 1:
        return "APPEARS_ONLY", counts
    if leaves >= n - 1:
        return "LEAVES_ONLY", counts
    if appears <= n / 2:
        return "NOT_FOLLOWS", counts
    return "INCONCLUSIVE", counts


def shape_label(rows_both, rows_p, delta, min_cases):
    """HÌNH: the VỊ TRÍ table when enough cases hold both P_E and Q_E; else on P_E alone (APPEARANCE_ONLY,
    NO_APPEARANCE or INCONCLUSIVE_SHAPE), never FOLLOWS; else INCONCLUSIVE."""
    if len(rows_both) >= min_cases:
        label, counts = follow_label(rows_both, delta, min_cases)
        return label, dict(counts, basis="P_E and Q_E")
    n = len(rows_p)
    appears = sum(1 for p in rows_p if p >= delta)
    counts = {"n": n, "k": n - 1, "appears": appears, "basis": "P_E only", "cases_with_both": len(rows_both)}
    if n < min_cases:
        return "INCONCLUSIVE", dict(counts, reason=f"{n} case(s) with P_E < {min_cases}")
    if appears >= n - 1:
        return "APPEARANCE_ONLY", counts
    if appears <= n / 2:
        return "NO_APPEARANCE", counts
    return "INCONCLUSIVE_SHAPE", counts


def response_labels(cases, cfg):
    """The three response labels from ``{label: case_comparisons(...)}`` (completeness is checked elsewhere)."""
    rule = cfg["decision"]
    delta, level_max, floor = rule["delta_f"], rule["level_max_f"], rule["min_cases"]
    rows = [(c["A"], c["L"]) for c in cases.values() if c["A"] is not None and c["L"] is not None]
    adherence = adherence_label(rows, delta, level_max, floor)
    rows = [(c["a_P"], c["a_Q"]) for c in cases.values() if c["a_P"] is not None and c["a_Q"] is not None]
    location = follow_label(rows, delta, floor)
    both = [(c["a_PE"], c["a_QE"]) for c in cases.values() if c["a_PE"] is not None and c["a_QE"] is not None]
    only_p = [c["a_PE"] for c in cases.values() if c["a_PE"] is not None]
    shape = shape_label(both, only_p, delta, floor)
    return {"adherence": adherence, "location": location, "shape": shape}


def arm_flags(units_by_arm, cfg):
    """Quality flags per arm from its units' metrics: SEAM (median seam ratio) and ANCHOR_DRIFT (median drift)."""
    flags = cfg["flags"]
    out = {}
    for arm, units in units_by_arm.items():
        seams = [u.get("seam", {}).get("ratio") for u in units]
        drifts = [u.get("drift", {}).get("mean_abs") for u in units]
        seam, drift = _median(seams), _median(drifts)
        out[arm] = {"seam_median": seam, "SEAM": seam is not None and seam > flags["seam_ratio"],
                    "drift_median": drift, "ANCHOR_DRIFT": drift is not None and drift > flags["anchor_drift_f"],
                    "units": len(units)}
    return out


def decide(cases, status, flags, cfg):
    """The three readings: BLOCKED, INCOMPLETE or the response label, with the quality axis beside it.

    ``status`` is ``{"blocked": reason or None, "failed_arms": set, "missing": {arm: count}}``.
    """
    labels = response_labels(cases, cfg)
    out = {}
    for name, arms in COMPARISON_ARMS.items():
        response, counts = labels[name]
        failed = sorted(set(arms) & set(status["failed_arms"]))
        missing = {arm: status["missing"].get(arm, 0) for arm in arms if status["missing"].get(arm, 0)}
        if status.get("blocked"):
            response, counts = "BLOCKED", {"reason": status["blocked"]}
        elif failed:
            response, counts = "BLOCKED", {"reason": f"failed unit(s) in {failed}"}
        elif missing:
            response, counts = "INCOMPLETE", {"missing_units": missing}
        quality = [f"{flag}:{arm}" for arm in arms for flag in ("SEAM", "ANCHOR_DRIFT")
                   if flags.get(arm, {}).get(flag)]
        reading = "EFFECT_WITH_ARTIFACTS" if response in POSITIVE and quality else response
        out[name] = {"response": response, "reading": reading, "quality_flags": quality, "counts": counts,
                     "image_review": "pending (researcher)"}
    return out


def dark_without_label(cases, cfg):
    """DARK_WITHOUT_LABEL: the median over cases of N0's mean core level is at most the flag level."""
    values = [c["N0_K"] for c in cases.values() if c["N0_K"] is not None]
    median = _median(values)
    return {"median_N0_K": median, "cases": len(values),
            "flag": median is not None and median <= cfg["flags"]["dark_without_label_f"]}


# ----------------------------------------------------------------------------------------------- parity ----

def parity(r_units, test_record, levels, seeds, cfg):
    """R against test_r1's arm A, per case and seed: ``delta_f = (R - A) / (brain - mu)`` on the raw core median.

    ``r_units`` is ``{label: {seed: metrics}}``; ``levels`` is ``{label: level}``. Block above ``block_f``,
    PARITY_DRIFT above ``flag_f``. A scalar screen, not a proof that every pixel equals test_r1's.
    """
    rule = cfg["parity"]
    rows, worst = {}, 0.0
    for label in sorted(r_units):
        stored = test_record["results"]["K1"]["patients"][label]["seeds"]
        scale = float(levels[label]["brain"]) - float(levels[label]["mu"])
        rows[label] = {}
        for seed in seeds:
            value = r_units[label][seed]["core_median_raw"]
            reference = float(stored[str(seed)]["A"])
            delta_f = (value - reference) / scale
            rows[label][str(seed)] = {"R": value, "test_r1_A": reference, "delta_raw": value - reference,
                                      "delta_f": delta_f}
            worst = max(worst, abs(delta_f))
    return {"max_abs_delta_f": worst, "block_f": rule["block_f"], "flag_f": rule["flag_f"],
            "pass": worst <= rule["block_f"], "PARITY_DRIFT": worst > rule["flag_f"], "cases": rows,
            "note": "scalar screen on the raw core median (cavity_test.core_median), not pixel identity"}


def check_inputs(rebuilt, test_record, cfg):
    """Roster, cohorts, slabs and levels rebuilt here against test_r1's record; a list of problems (empty: equal).

    ``rebuilt`` is ``{label: {"cohort", "item", "slab_start", "level"}}``. Levels may differ by float rounding up
    to ``parity.level_max_abs_raw``; the scale ``brain - mu`` must be at least ``parity.min_scale_raw``.
    """
    rule, problems = cfg["parity"], []
    stored = test_record["results"]["K1"]["patients"]
    items = test_record["items"]
    if sorted(rebuilt) != sorted(stored) or sorted(rebuilt) != sorted(items):
        return ["the rebuilt roster differs from test_r1's"]
    for label, entry in sorted(rebuilt.items()):
        if [entry["cohort"], entry["item"]] != list(items[label]) or entry["cohort"] != stored[label]["cohort"]:
            problems.append(f"{label}: cohort or item differs from test_r1")
        if entry["slab_start"] != stored[label]["slab_start"]:
            problems.append(f"{label}: slab start differs from test_r1")
        for key in ("mu", "brain", "value"):
            if abs(float(entry["level"][key]) - float(stored[label]["level"][key])) > rule["level_max_abs_raw"]:
                problems.append(f"{label}: level {key} differs from test_r1")
        if float(entry["level"]["brain"]) - float(entry["level"]["mu"]) < rule["min_scale_raw"]:
            problems.append(f"{label}: brain - mu below {rule['min_scale_raw']}")
    return problems


# ------------------------------------------------------------------------------------------------ tables ----

def _round(value, digits=4):
    if value is None or isinstance(value, bool) or not isinstance(value, float):
        return value
    return round(value, digits) if math.isfinite(value) else None


def cases_table(summary):
    """CSV text: one row per case with its cohort and readouts (f units)."""
    buffer = io.StringIO()
    names = ("A", "L", "a_P", "a_Q", "a_PE", "a_QE", "N0_K")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["case", "cohort", *names, *[f"baseline_{n}" for n in names[:-1]], "na"])
    for label, case in sorted(summary["cases"].items()):
        values = [_round(case["comparisons"][n]) for n in names]
        base = [_round(case["baseline"].get(n)) for n in names[:-1]]
        writer.writerow([label, case["cohort"], *values, *base, "; ".join(f"{k}: {v}" for k, v in case["na"].items())])
    return buffer.getvalue()


def units_table(units):
    """CSV text: one row per unit with its main readouts."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["unit", "status", "batch", "seconds", "peak_gib", "K", "P_S", "Q_S", "P_E", "Q_E", "own",
                     "core_median_raw", "dice_SK", "dice_SS", "dice_SE", "tissue_mae", "tissue_pearson",
                     "bright", "bright_reference", "drift", "seam_ratio"])
    for key, unit in sorted(units.items()):
        m = unit.get("metrics") or {}
        med, d = m.get("medians", {}), m.get("dice", {})
        writer.writerow([key, unit.get("status"), unit.get("batch"), _round(unit.get("seconds"), 1),
                         _round(unit.get("peak_gib"), 2), *[_round(med.get(n)) for n in ("K", "P_S", "Q_S", "P_E",
                                                                                         "Q_E", "own")],
                         _round(m.get("core_median_raw"), 6), *[_round(d.get(n)) for n in ("SK", "SS", "SE")],
                         _round((m.get("tissue") or {}).get("mae")), _round((m.get("tissue") or {}).get("pearson")),
                         _round((m.get("bright") or {}).get("fraction")),
                         _round((m.get("bright") or {}).get("reference_fraction")),
                         _round((m.get("drift") or {}).get("mean_abs")), _round((m.get("seam") or {}).get("ratio"))])
    return buffer.getvalue()
